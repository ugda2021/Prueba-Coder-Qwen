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
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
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


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def classic_paint_experience():
    """Serve a nostalgic early-2000s PC drawing canvas."""
    return """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Classic PC Paint Pad</title>
  <style>
    :root {
      --chrome: #c0c0c0;
      --chrome-dark: #808080;
      --chrome-light: #ffffff;
      --desktop: #008080;
      --title: #000080;
      --title-active: linear-gradient(90deg, #000080, #1084d0);
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      min-height: 100vh;
      background:
        radial-gradient(circle at 14px 14px, rgba(255,255,255,.14) 1px, transparent 2px) 0 0/32px 32px,
        var(--desktop);
      color: #000;
      font-family: "MS Sans Serif", Tahoma, Verdana, sans-serif;
      font-size: 13px;
      display: grid;
      place-items: center;
      padding: 18px;
    }

    .window {
      width: min(980px, 100%);
      background: var(--chrome);
      border: 2px solid;
      border-color: var(--chrome-light) #404040 #404040 var(--chrome-light);
      box-shadow: 10px 10px 0 rgba(0,0,0,.24);
    }

    .titlebar {
      height: 30px;
      margin: 3px;
      padding: 5px 7px;
      color: white;
      background: var(--title-active);
      display: flex;
      align-items: center;
      justify-content: space-between;
      font-weight: 700;
      letter-spacing: .2px;
    }

    .window-buttons { display: flex; gap: 3px; }

    .window-button,
    button,
    select,
    input[type="color"] {
      background: var(--chrome);
      border: 2px solid;
      border-color: var(--chrome-light) var(--chrome-dark) var(--chrome-dark) var(--chrome-light);
      color: #000;
      font: inherit;
    }

    .window-button {
      width: 20px;
      height: 18px;
      display: grid;
      place-items: center;
      line-height: 1;
    }

    button {
      min-height: 28px;
      padding: 3px 10px;
      cursor: pointer;
    }

    button:active,
    button.active {
      border-color: var(--chrome-dark) var(--chrome-light) var(--chrome-light) var(--chrome-dark);
      padding: 4px 9px 2px 11px;
      background: #d0d0d0;
    }

    .menubar, .toolbar, .statusbar {
      display: flex;
      gap: 8px;
      align-items: center;
      padding: 6px 8px;
      border-top: 1px solid var(--chrome-light);
      border-bottom: 1px solid var(--chrome-dark);
      flex-wrap: wrap;
    }

    .menubar span { text-decoration: underline; }

    .workspace {
      display: grid;
      grid-template-columns: 128px 1fr;
      gap: 8px;
      padding: 8px;
    }

    .toolbox, .canvas-wrap, .palette {
      border: 2px solid;
      border-color: var(--chrome-dark) var(--chrome-light) var(--chrome-light) var(--chrome-dark);
      background: #d7d7d7;
      padding: 8px;
    }

    .toolbox { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; align-content: start; }
    .toolbox button { min-width: 0; padding-inline: 4px; }

    .canvas-wrap {
      overflow: auto;
      min-height: 530px;
      background:
        linear-gradient(45deg, #bbb 25%, transparent 25%),
        linear-gradient(-45deg, #bbb 25%, transparent 25%),
        linear-gradient(45deg, transparent 75%, #bbb 75%),
        linear-gradient(-45deg, transparent 75%, #bbb 75%);
      background-size: 20px 20px;
      background-position: 0 0, 0 10px, 10px -10px, -10px 0;
    }

    canvas {
      display: block;
      background: white;
      border: 1px solid #111;
      image-rendering: pixelated;
      cursor: crosshair;
      touch-action: none;
    }

    .palette {
      margin: 0 8px 8px;
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(26px, 1fr));
      gap: 5px;
    }

    .swatch {
      height: 24px;
      min-height: 24px;
      padding: 0;
      border-width: 2px;
    }

    .statusbar { justify-content: space-between; border-bottom: 0; }
    .field { border: 1px inset #fff; padding: 3px 8px; min-width: 150px; background: #d7d7d7; }

    @media (max-width: 720px) {
      .workspace { grid-template-columns: 1fr; }
      .toolbox { grid-template-columns: repeat(4, 1fr); }
    }
  </style>
</head>
<body>
  <main class="window" aria-label="Classic PC Paint Pad">
    <div class="titlebar">
      <span>🎨 Untitled - Classic Paint Pad</span>
      <div class="window-buttons" aria-hidden="true"><span class="window-button">_</span><span class="window-button">□</span><span class="window-button">×</span></div>
    </div>
    <nav class="menubar" aria-label="Application menu"><span>File</span><span>Edit</span><span>View</span><span>Image</span><span>Colors</span><span>Help</span></nav>
    <section class="toolbar" aria-label="Paint controls">
      <label>Size <select id="brushSize"><option>2</option><option selected>4</option><option>8</option><option>14</option><option>24</option></select></label>
      <label>Custom color <input id="customColor" type="color" value="#000000" /></label>
      <button id="clearBtn">New</button>
      <button id="saveBtn">Save BMP-ish PNG</button>
    </section>
    <section class="workspace">
      <aside class="toolbox" aria-label="Tools">
        <button class="active" data-tool="pencil">✏️ Pencil</button>
        <button data-tool="brush">🖌 Brush</button>
        <button data-tool="eraser">▣ Eraser</button>
        <button data-tool="line">╱ Line</button>
        <button data-tool="rect">□ Box</button>
        <button data-tool="circle">○ Oval</button>
      </aside>
      <div class="canvas-wrap"><canvas id="paint" width="800" height="500"></canvas></div>
    </section>
    <section id="palette" class="palette" aria-label="Color palette"></section>
    <footer class="statusbar"><span class="field" id="status">Ready</span><span class="field">Early-2000s mode: on</span></footer>
  </main>

  <script>
    const canvas = document.getElementById('paint');
    const ctx = canvas.getContext('2d');
    const brushSize = document.getElementById('brushSize');
    const customColor = document.getElementById('customColor');
    const status = document.getElementById('status');
    const colors = ['#000000','#808080','#800000','#808000','#008000','#008080','#000080','#800080','#ffffff','#c0c0c0','#ff0000','#ffff00','#00ff00','#00ffff','#0000ff','#ff00ff','#f4a460','#ffd700','#90ee90','#87ceeb','#ffb6c1','#4b0082'];
    let tool = 'pencil', color = '#000000', drawing = false, start = null, snapshot = null;

    ctx.fillStyle = '#fff';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    function point(event) {
      const rect = canvas.getBoundingClientRect();
      return { x: Math.round(event.clientX - rect.left), y: Math.round(event.clientY - rect.top) };
    }

    function drawShape(current) {
      ctx.putImageData(snapshot, 0, 0);
      ctx.strokeStyle = color;
      ctx.lineWidth = Number(brushSize.value);
      ctx.beginPath();
      if (tool === 'line') {
        ctx.moveTo(start.x, start.y); ctx.lineTo(current.x, current.y);
      } else if (tool === 'rect') {
        ctx.rect(start.x, start.y, current.x - start.x, current.y - start.y);
      } else if (tool === 'circle') {
        ctx.ellipse((start.x + current.x) / 2, (start.y + current.y) / 2, Math.abs(current.x - start.x) / 2, Math.abs(current.y - start.y) / 2, 0, 0, Math.PI * 2);
      }
      ctx.stroke();
    }

    canvas.addEventListener('pointerdown', event => {
      drawing = true;
      start = point(event);
      snapshot = ctx.getImageData(0, 0, canvas.width, canvas.height);
      ctx.beginPath();
      ctx.moveTo(start.x, start.y);
      canvas.setPointerCapture(event.pointerId);
    });

    canvas.addEventListener('pointermove', event => {
      const current = point(event);
      status.textContent = `${current.x}, ${current.y} px`;
      if (!drawing) return;
      if (['line', 'rect', 'circle'].includes(tool)) return drawShape(current);
      ctx.strokeStyle = tool === 'eraser' ? '#ffffff' : color;
      ctx.lineWidth = tool === 'brush' ? Number(brushSize.value) * 2 : Number(brushSize.value);
      ctx.lineTo(current.x, current.y);
      ctx.stroke();
    });

    canvas.addEventListener('pointerup', () => { drawing = false; });
    canvas.addEventListener('pointerleave', () => { drawing = false; });

    document.querySelectorAll('[data-tool]').forEach(button => button.addEventListener('click', () => {
      document.querySelectorAll('[data-tool]').forEach(item => item.classList.remove('active'));
      button.classList.add('active');
      tool = button.dataset.tool;
      status.textContent = `${button.textContent.trim()} selected`;
    }));

    const palette = document.getElementById('palette');
    colors.forEach(value => {
      const button = document.createElement('button');
      button.className = 'swatch';
      button.style.background = value;
      button.title = value;
      button.addEventListener('click', () => { color = value; customColor.value = value; });
      palette.appendChild(button);
    });

    customColor.addEventListener('input', event => { color = event.target.value; });
    document.getElementById('clearBtn').addEventListener('click', () => { ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, canvas.width, canvas.height); });
    document.getElementById('saveBtn').addEventListener('click', () => {
      const link = document.createElement('a');
      link.download = 'classic-paint-pad.png';
      link.href = canvas.toDataURL('image/png');
      link.click();
    });
  </script>
</body>
</html>
    """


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
