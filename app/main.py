"""
FastAPI main application module.

Provides RESTful API endpoints for:
- Image upload and processing
- Job status checking
- Health checks
- Metrics exposure
- Direct download of processed images
"""

import os
import io
import base64
import time
import tempfile
import shutil
from pathlib import Path
from typing import Optional, Dict, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, Form, HTTPException, BackgroundTasks, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
import structlog

from app.config import settings, get_settings
from app.worker import process_image_task, celery_app
from app.pipeline import validate_image


# Configure structured logging
if settings.LOG_FORMAT == "json":
    structlog.configure(
        processors=[
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(settings.LOG_LEVEL),
    )
else:
    structlog.configure(
        processors=[
            structlog.dev.ConsoleRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(settings.LOG_LEVEL),
    )

logger = structlog.get_logger()


# Temporary storage for results (in production, use Redis or OSS)
TEMP_RESULTS_DIR = Path("/tmp/image_upscaler_results")
TEMP_RESULTS_DIR.mkdir(parents=True, exist_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager for startup/shutdown events."""
    # Startup
    logger.info("Starting Image Upscaling Service", config={
        "host": settings.API_HOST,
        "port": settings.API_PORT,
        "gpu_available": not settings.FORCE_CPU,
        "oss_enabled": settings.OSS_ENABLED,
    })

    # Clean temp directories on startup
    if settings.CLEANUP_ON_START:
        _cleanup_temp_directories()

    yield

    # Shutdown
    logger.info("Shutting down Image Upscaling Service")
    _cleanup_temp_directories()


def _cleanup_temp_directories():
    """Clean up temporary directories."""
    for temp_dir in [TEMP_RESULTS_DIR, Path(settings.TEMP_DIR)]:
        if temp_dir.exists():
            try:
                shutil.rmtree(temp_dir, ignore_errors=True)
                temp_dir.mkdir(parents=True, exist_ok=True)
                logger.info(f"Cleaned temp directory: {temp_dir}")
            except Exception as e:
                logger.warning(f"Failed to clean {temp_dir}: {e}")


# Initialize FastAPI app
app = FastAPI(
    title=settings.API_TITLE,
    version=settings.API_VERSION,
    description="""
## Image Upscaling Service

AI-powered image upscaling with precise dimension and file size control.

### Features:
- **AI Upscaling**: Real-ESRGAN model for high-quality enhancement
- **Adaptive Compression**: Binary search algorithm to hit target file size
- **Async Processing**: Celery-based task queue for scalability
- **GPU Acceleration**: Automatic GPU detection with CPU fallback

### Endpoints:
- `POST /upload` - Upload and process an image
- `GET /status/{job_id}` - Check processing status
- `GET /download/{job_id}/{filename}` - Download processed image
- `GET /health` - Health check endpoint
- `GET /metrics` - Prometheus metrics
    """,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
)


# Request/Response Models
class UploadResponse(BaseModel):
    """Response model for upload endpoint."""
    success: bool
    job_id: str
    status: str
    message: str
    estimated_time_seconds: Optional[int] = None


class StatusResponse(BaseModel):
    """Response model for status endpoint."""
    job_id: str
    status: str
    progress: Optional[float] = None
    current_step: Optional[str] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    error_type: Optional[str] = None


class HealthResponse(BaseModel):
    """Response model for health endpoint."""
    status: str
    version: str
    gpu_available: bool
    redis_connected: bool
    oss_configured: bool
    timestamp: float


# Metrics storage (in production, use Prometheus)
metrics_data = {
    "requests_total": 0,
    "processing_total": 0,
    "processing_failed": 0,
    "total_processing_time_seconds": 0.0,
    "images_processed": 0,
}


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """
    Health check endpoint.

    Returns service status, GPU availability, and dependency connectivity.
    """
    # Check Redis connection
    redis_connected = False
    try:
        celery_app.connection().ensure_connection(max_retries=1)
        redis_connected = True
    except Exception:
        pass

    # Check GPU availability
    gpu_available = False
    try:
        import torch
        gpu_available = torch.cuda.is_available() and not settings.FORCE_CPU
    except Exception:
        pass

    return HealthResponse(
        status="healthy",
        version=settings.API_VERSION,
        gpu_available=gpu_available,
        redis_connected=redis_connected,
        oss_configured=settings.OSS_ENABLED,
        timestamp=time.time(),
    )


@app.get("/metrics", tags=["Metrics"])
async def get_metrics():
    """
    Get service metrics.

    Returns request counts, processing statistics, and performance data.
    """
    avg_processing_time = (
        metrics_data["total_processing_time_seconds"] / max(metrics_data["images_processed"], 1)
    )

    return {
        "requests_total": metrics_data["requests_total"],
        "processing_total": metrics_data["processing_total"],
        "processing_failed": metrics_data["processing_failed"],
        "images_processed": metrics_data["images_processed"],
        "average_processing_time_seconds": round(avg_processing_time, 3),
        "success_rate": round(
            metrics_data["images_processed"] / max(metrics_data["processing_total"], 1) * 100, 2
        ),
    }


@app.post("/upload", response_model=UploadResponse, tags=["Processing"])
async def upload_image(
    file: UploadFile = File(..., description="Image file to upscale (JPG, PNG, WebP)"),
    target_width: int = Form(..., ge=64, le=4096, description="Target width in pixels"),
    target_height: int = Form(..., ge=64, le=4096, description="Target height in pixels"),
    target_size_kb: int = Form(..., gt=0, le=50000, description="Target file size in KB"),
    output_format: Optional[str] = Form(None, description="Optional output format override"),
):
    """
    Upload and process an image for upscaling.

    The image will be:
    1. Validated (format, size, dimensions)
    2. Enqueued for async processing
    3. Upscaled using Real-ESRGAN AI model
    4. Compressed to meet target file size

    Args:
        file: Image file to process
        target_width: Desired width in pixels
        target_height: Desired height in pixels
        target_size_kb: Target file size in kilobytes
        output_format: Optional format override (JPEG, PNG, WEBP)

    Returns:
        Job ID for tracking progress
    """
    metrics_data["requests_total"] += 1

    # Validate file type
    if file.content_type not in settings.ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type: {file.content_type}. Allowed: {settings.ALLOWED_MIME_TYPES}",
        )

    # Read file content
    try:
        file_bytes = await file.read()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read file: {str(e)}")

    # Validate image (quick sync validation)
    try:
        validate_image(file_bytes, file.filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Encode to base64 for Celery task
    file_bytes_b64 = base64.b64encode(file_bytes).decode("utf-8")

    # Queue the task
    try:
        task = process_image_task.delay(
            file_bytes_b64=file_bytes_b64,
            filename=file.filename,
            target_width=target_width,
            target_height=target_height,
            target_size_kb=target_size_kb,
            output_format=output_format,
        )
        job_id = task.id

        logger.info("Image upload queued", job_id=job_id, filename=file.filename)

        return UploadResponse(
            success=True,
            job_id=job_id,
            status="queued",
            message="Image queued for processing",
            estimated_time_seconds=30,  # Estimate based on typical processing time
        )

    except Exception as e:
        logger.error("Failed to queue task", error=str(e))
        metrics_data["processing_failed"] += 1
        raise HTTPException(status_code=500, detail=f"Failed to queue task: {str(e)}")


@app.get("/status/{job_id}", response_model=StatusResponse, tags=["Processing"])
async def get_status(job_id: str):
    """
    Get the status of a processing job.

    Returns current progress, step information, and results when complete.
    """
    try:
        result = celery_app.AsyncResult(job_id)

        if result.state == "PENDING":
            return StatusResponse(
                job_id=job_id,
                status="pending",
                message="Job is waiting to be processed",
            )

        elif result.state == "STARTED":
            return StatusResponse(
                job_id=job_id,
                status="started",
                message="Job is being processed",
            )

        elif result.state == "PROGRESS":
            info = result.info
            return StatusResponse(
                job_id=job_id,
                status="processing",
                progress=info.get("progress", 0),
                current_step=info.get("current_step", ""),
            )

        elif result.state == "SUCCESS":
            metrics_data["images_processed"] += 1
            if result.result.get("success"):
                processing_time = result.result.get("total_processing_time_seconds", 0)
                metrics_data["total_processing_time_seconds"] += processing_time

            return StatusResponse(
                job_id=job_id,
                status="completed",
                result=result.result,
            )

        elif result.state == "FAILURE":
            metrics_data["processing_failed"] += 1
            return StatusResponse(
                job_id=job_id,
                status="failed",
                error=str(result.result) if isinstance(result.result, Exception) else str(result.result),
                error_type="TASK_FAILURE",
            )

        else:
            return StatusResponse(
                job_id=job_id,
                status=result.state.lower(),
            )

    except Exception as e:
        logger.error("Failed to get job status", job_id=job_id, error=str(e))
        raise HTTPException(status_code=500, detail=f"Failed to get status: {str(e)}")


@app.get("/download/{job_id}/{filename}", tags=["Processing"])
async def download_result(job_id: str, filename: str):
    """
    Download a processed image.

    Note: In production with OSS enabled, this redirects to the OSS URL.
    For local storage, serves the file from temporary storage.
    """
    # Try to find the file in temp storage
    result_dir = TEMP_RESULTS_DIR / job_id

    if not result_dir.exists():
        # Try to get from result if completed
        result = celery_app.AsyncResult(job_id)
        if result.state == "SUCCESS" and result.result:
            # Store result for download
            result_dir.mkdir(parents=True, exist_ok=True)
            output_path = result_dir / filename

            # This would need the actual image data stored
            # For now, return error if not found
            pass

        raise HTTPException(status_code=404, detail="Processed image not found")

    file_path = result_dir / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")

    # Determine media type
    ext = Path(filename).suffix.lower()
    media_types = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }
    media_type = media_types.get(ext, "application/octet-stream")

    return StreamingResponse(
        open(file_path, "rb"),
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "X-Job-ID": job_id,
        },
    )


@app.delete("/results/{job_id}", tags=["Processing"])
async def delete_result(job_id: str):
    """
    Delete processing results for a job.

    Cleans up temporary files associated with the job.
    """
    result_dir = TEMP_RESULTS_DIR / job_id

    if result_dir.exists():
        try:
            shutil.rmtree(result_dir)
            return {"success": True, "message": f"Deleted results for job {job_id}"}
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to delete: {str(e)}")

    raise HTTPException(status_code=404, detail="Job results not found")


# Background cleanup task
async def periodic_cleanup():
    """Periodic cleanup of old results."""
    from app.worker import cleanup_old_results

    try:
        result = cleanup_old_results.delay(max_age_hours=24)
        logger.info("Cleanup task scheduled", task_id=result.id)
    except Exception as e:
        logger.warning("Failed to schedule cleanup", error=str(e))


# Run background tasks on startup
@app.on_event("startup")
async def startup_event():
    """Schedule periodic cleanup on startup."""
    # Note: In production, use Celery Beat for scheduled tasks
    pass
