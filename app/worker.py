"""
Celery worker for asynchronous image processing tasks.

Handles:
- Task queue management
- GPU fallback logic
- Result storage and cleanup
- Progress tracking
"""

import os
import io
import time
import tempfile
import shutil
from pathlib import Path
from typing import Dict, Any, Optional
from celery import Celery
from celery.exceptions import SoftTimeLimitExceeded

from app.config import settings
from app.pipeline import process_image_pipeline, validate_image


# Initialize Celery
celery_app = Celery(
    "image_upscaler",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
    include=["app.worker"],
)

# Celery configuration
celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_time_limit=settings.TASK_TIMEOUT_SECONDS,
    task_soft_time_limit=settings.TASK_TIMEOUT_SECONDS - 30,
    worker_prefetch_multiplier=1,  # Process one task at a time per worker
    worker_max_tasks_per_child=50,  # Restart worker after N tasks to free memory
)


class TaskProgress:
    """Helper class to track task progress."""

    def __init__(self, task_id: str):
        self.task_id = task_id
        self.steps_completed = 0
        self.total_steps = 5
        self.current_step = ""

    def update(self, step: str):
        """Update current step."""
        self.current_step = step
        self.steps_completed += 1

    def get_progress(self) -> float:
        """Get progress as percentage."""
        return (self.steps_completed / self.total_steps) * 100


@celery_app.task(bind=True, name="app.worker.process_image_task")
def process_image_task(
    self,
    file_bytes_b64: str,
    filename: str,
    target_width: int,
    target_height: int,
    target_size_kb: int,
    output_format: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Celery task for processing uploaded images.

    Args:
        self: Celery task instance (for bind=True)
        file_bytes_b64: Base64 encoded image bytes
        filename: Original filename
        target_width: Target width in pixels
        target_height: Target height in pixels
        target_size_kb: Target file size in KB
        output_format: Optional output format override

    Returns:
        Dict with processing results or error information
    """
    import base64

    task_id = self.request.id
    start_time = time.time()
    temp_files = []

    try:
        # Decode base64
        file_bytes = base64.b64decode(file_bytes_b64)

        # Initialize progress tracker
        progress = TaskProgress(task_id)

        # Step 1: Validate input
        progress.update("Validating image")
        self.update_state(state="PROGRESS", meta={
            "progress": progress.get_progress(),
            "current_step": progress.current_step,
        })

        validation = validate_image(file_bytes, filename)

        # Step 2: Process image
        progress.update("Upscaling with AI")
        self.update_state(state="PROGRESS", meta={
            "progress": progress.get_progress(),
            "current_step": progress.current_step,
        })

        result = process_image_pipeline(
            file_bytes=file_bytes,
            filename=filename,
            target_width=target_width,
            target_height=target_height,
            target_size_kb=target_size_kb,
            output_format=output_format,
        )

        # Step 3: Save result to temp file
        progress.update("Saving result")
        self.update_state(state="PROGRESS", meta={
            "progress": progress.get_progress(),
            "current_step": progress.current_step,
        })

        # Create temp file for result
        temp_dir = tempfile.mkdtemp(prefix="upscaler_result_")
        temp_files.append(temp_dir)

        output_ext = result["output_format"].lower()
        if output_ext == "jpeg":
            output_ext = "jpg"

        output_filename = f"upscaled_{Path(filename).stem}.{output_ext}"
        output_path = os.path.join(temp_dir, output_filename)

        with open(output_path, "wb") as f:
            f.write(result["image_data"])

        # Step 4: Upload to OSS if enabled
        progress.update("Uploading to storage")
        self.update_state(state="PROGRESS", meta={
            "progress": progress.get_progress(),
            "current_step": progress.current_step,
        })

        download_url = None
        oss_info = None

        if settings.OSS_ENABLED:
            try:
                from app.storage import upload_to_oss
                oss_info = upload_to_oss(output_path, output_filename)
                download_url = oss_info.get("url")
            except Exception as e:
                print(f"[WARNING] OSS upload failed: {e}. Using local path.")

        # If no OSS, create temporary download URL (valid for limited time)
        if not download_url:
            # In production, this would be served via a dedicated endpoint
            download_url = f"/download/{task_id}/{output_filename}"

        # Prepare response (exclude large binary data)
        processing_time = time.time() - start_time

        response = {
            "success": True,
            "task_id": task_id,
            "status": "completed",
            "download_url": download_url,
            "filename": output_filename,
            "validation": result["validation"],
            "upscale_metadata": result["upscale_metadata"],
            "compression_metadata": result["compression_metadata"],
            "output_format": result["output_format"],
            "total_processing_time_seconds": round(processing_time, 3),
            "oss_info": oss_info,
        }

        # Clean up temp files
        progress.update("Cleaning up")
        _cleanup_temp_files(temp_files)

        return response

    except SoftTimeLimitExceeded:
        _cleanup_temp_files(temp_files)
        return {
            "success": False,
            "task_id": task_id,
            "status": "failed",
            "error": "Processing timeout exceeded",
            "error_type": "TIMEOUT",
        }

    except ValueError as e:
        _cleanup_temp_files(temp_files)
        return {
            "success": False,
            "task_id": task_id,
            "status": "failed",
            "error": str(e),
            "error_type": "VALIDATION_ERROR",
        }

    except Exception as e:
        print(f"[ERROR] Task {task_id} failed: {e}")
        _cleanup_temp_files(temp_files)
        return {
            "success": False,
            "task_id": task_id,
            "status": "failed",
            "error": str(e),
            "error_type": "PROCESSING_ERROR",
        }


def _cleanup_temp_files(paths: list):
    """Clean up temporary files and directories."""
    for path in paths:
        try:
            if os.path.exists(path):
                if os.path.isdir(path):
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    os.remove(path)
        except Exception as e:
            print(f"[WARNING] Failed to clean up {path}: {e}")


@celery_app.task(name="app.worker.cleanup_old_results")
def cleanup_old_results(max_age_hours: int = 24) -> Dict[str, Any]:
    """
    Periodic task to clean up old processing results.

    Args:
        max_age_hours: Maximum age of results to keep

    Returns:
        Dict with cleanup statistics
    """
    temp_base = Path(settings.TEMP_DIR)
    cleaned_count = 0
    freed_bytes = 0

    if not temp_base.exists():
        return {"cleaned_count": 0, "freed_bytes": 0}

    import time
    current_time = time.time()
    max_age_seconds = max_age_hours * 3600

    for item in temp_base.iterdir():
        try:
            mtime = item.stat().st_mtime
            age_seconds = current_time - mtime

            if age_seconds > max_age_seconds:
                if item.is_dir():
                    size = sum(f.stat().st_size for f in item.rglob("*") if f.is_file())
                    shutil.rmtree(item, ignore_errors=True)
                else:
                    size = item.stat().st_size
                    item.unlink()

                cleaned_count += 1
                freed_bytes += size
        except Exception as e:
            print(f"[WARNING] Failed to clean {item}: {e}")

    return {
        "cleaned_count": cleaned_count,
        "freed_bytes": freed_bytes,
        "freed_mb": round(freed_bytes / 1024 / 1024, 2),
    }
