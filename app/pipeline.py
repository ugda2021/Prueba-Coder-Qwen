"""
Pipeline module for image processing operations.

Contains pure functions for:
- Image validation
- AI upscaling with Real-ESRGAN
- Adaptive compression with binary search

Real-ESRGAN is chosen over SwinIR because:
1. Better handling of real-world artifacts (noise, compression artifacts)
2. More robust for general photo enhancement
3. Faster inference on typical hardware
4. MIT license (permissive for commercial use)
"""

import io
import os
import tempfile
import time
from pathlib import Path
from typing import Tuple, Optional, Dict, Any
from PIL import Image
import numpy as np
import cv2
import torch
from realesrgan import RealESRGANer
from basicsr.archs.rrdbnet_arch import RRDBNet

from app.config import settings


def validate_image(file_bytes: bytes, filename: str) -> Dict[str, Any]:
    """
    Validate uploaded image file.

    Args:
        file_bytes: Raw bytes of the uploaded file
        filename: Original filename

    Returns:
        Dict with validation result and metadata

    Raises:
        ValueError: If validation fails
    """
    # Check file extension
    ext = Path(filename).suffix.lower().lstrip(".")
    if ext not in settings.ALLOWED_EXTENSIONS:
        raise ValueError(f"Invalid file extension: {ext}. Allowed: {settings.ALLOWED_EXTENSIONS}")

    # Check file size
    if len(file_bytes) > settings.MAX_UPLOAD_SIZE_BYTES:
        raise ValueError(
            f"File too large: {len(file_bytes) / 1024 / 1024:.2f}MB. "
            f"Max: {settings.MAX_UPLOAD_SIZE_MB}MB"
        )

    # Validate MIME type by reading magic bytes
    try:
        img = Image.open(io.BytesIO(file_bytes))
        img.verify()
    except Exception as e:
        raise ValueError(f"Invalid image file: {str(e)}")

    # Re-open to get dimensions (verify() closes the image)
    img = Image.open(io.BytesIO(file_bytes))
    width, height = img.size

    # Check minimum dimensions
    if width < settings.MIN_DIMENSION or height < settings.MIN_DIMENSION:
        raise ValueError(
            f"Image too small: {width}x{height}. "
            f"Min dimension: {settings.MIN_DIMENSION}px"
        )

    # Get format info
    format_map = {
        "JPEG": "image/jpeg",
        "PNG": "image/png",
        "WEBP": "image/webp",
    }
    mime_type = format_map.get(img.format, "")

    if mime_type not in settings.ALLOWED_MIME_TYPES:
        raise ValueError(f"Invalid MIME type: {mime_type}")

    return {
        "valid": True,
        "width": width,
        "height": height,
        "format": img.format,
        "mime_type": mime_type,
        "size_bytes": len(file_bytes),
        "extension": ext,
    }


def upscale_image(
    input_image: Image.Image,
    target_width: int,
    target_height: int,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """
    Upscale image using Real-ESRGAN model.

    Args:
        input_image: PIL Image to upscale
        target_width: Target width in pixels
        target_height: Target height in pixels

    Returns:
        Tuple of (upscaled PIL Image, metadata dict)
    """
    start_time = time.time()

    # Determine device
    if settings.FORCE_CPU:
        device = torch.device("cpu")
        device_info = "CPU (forced)"
    elif settings.MODEL_DEVICE:
        device = torch.device(settings.MODEL_DEVICE)
        device_info = settings.MODEL_DEVICE.upper()
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        device_info = f"GPU ({torch.cuda.get_device_name(0)})"
    else:
        device = torch.device("cpu")
        device_info = "CPU (no GPU available)"

    # Log device selection
    print(f"[PIPELINE] Using device: {device_info}")

    # Calculate scale factor
    orig_width, orig_height = input_image.size
    scale_width = target_width / orig_width
    scale_height = target_height / orig_height
    scale_factor = max(scale_width, scale_height)

    if scale_factor > settings.MAX_UPSCALE_FACTOR:
        print(
            f"[WARNING] Requested scale factor {scale_factor:.2f} exceeds max "
            f"{settings.MAX_UPSCALE_FACTOR}. Results may vary."
        )

    # Convert PIL to numpy (RGB)
    if input_image.mode != "RGB":
        input_image = input_image.convert("RGB")
    img_np = np.array(input_image)

    # Initialize Real-ESRGAN model
    # Using RRDBNet architecture with 6 blocks (good balance of quality/speed)
    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=6, num_grow_ch=32, scale=4)

    upsampler = RealESRGANer(
        scale=4,
        model_path=None,  # Will download automatically
        model=model,
        tile=256,  # Process in tiles to save memory
        tile_pad=10,
        pre_pad=0,
        half=True if device.type == "cuda" else False,  # Use FP16 on GPU
        device=device,
    )

    # Perform upscaling
    # Real-ESRGAN has fixed scale of 4, so we may need multiple passes or resize
    upscaled_np, _ = upsampler.enhance(img_np, outscale=scale_factor)

    # Convert back to PIL
    upscaled_image = Image.fromarray(cv2.cvtColor(upscaled_np, cv2.COLOR_BGR2RGB))

    # Final resize to exact target dimensions
    upscaled_image = upscaled_image.resize((target_width, target_height), Image.LANCZOS)

    inference_time = time.time() - start_time

    metadata = {
        "original_dimensions": (orig_width, orig_height),
        "target_dimensions": (target_width, target_height),
        "actual_dimensions": upscaled_image.size,
        "scale_factor": scale_factor,
        "device_used": device_info,
        "inference_time_seconds": round(inference_time, 3),
        "model": "Real-ESRGAN",
    }

    return upscaled_image, metadata


def compress_to_target_size(
    image: Image.Image,
    target_size_kb: int,
    output_format: str = "JPEG",
) -> Tuple[bytes, Dict[str, Any]]:
    """
    Compress image to target size using binary search on quality parameter.

    Uses iterative binary search approach:
    - Start with quality=95
    - Adjust based on resulting file size
    - Converge within ±5% tolerance or max iterations

    Args:
        image: PIL Image to compress
        target_size_kb: Target file size in KB
        output_format: Output format (JPEG, WEBP, PNG)

    Returns:
        Tuple of (compressed bytes, metadata dict)

    Raises:
        ValueError: If unable to reach target size within constraints
    """
    target_bytes = target_size_kb * 1024
    tolerance = settings.COMPRESSION_TOLERANCE
    min_bytes = target_bytes * (1 - tolerance)
    max_bytes = target_bytes * (1 + tolerance)

    start_time = time.time()
    iterations = 0

    # Binary search bounds
    low_quality = settings.MIN_QUALITY
    high_quality = settings.MAX_QUALITY
    best_result = None
    best_quality = None

    # For PNG, use compression level instead of quality
    if output_format.upper() == "PNG":
        return _compress_png(image, target_bytes, tolerance)

    while iterations < settings.COMPRESSION_MAX_ITERATIONS:
        iterations += 1
        quality = (low_quality + high_quality) // 2

        # Compress image
        buffer = io.BytesIO()
        save_kwargs = {"optimize": True, "quality": quality}

        if output_format.upper() == "WEBP":
            save_kwargs["method"] = 6  # Best compression
            image.save(buffer, format="WEBP", **save_kwargs)
        else:  # JPEG
            image.save(buffer, format="JPEG", **save_kwargs)

        result_bytes = buffer.getvalue()
        result_size = len(result_bytes)

        # Check if within tolerance
        if min_bytes <= result_size <= max_bytes:
            best_result = result_bytes
            best_quality = quality
            break

        # Adjust binary search bounds
        if result_size > max_bytes:
            # File too large, reduce quality
            high_quality = quality - 1
            if high_quality < settings.MIN_QUALITY:
                high_quality = settings.MIN_QUALITY
        else:
            # File too small, increase quality
            low_quality = quality + 1
            if low_quality > settings.MAX_QUALITY:
                low_quality = settings.MAX_QUALITY

        # Store best result so far (closest to target)
        if best_result is None:
            best_result = result_bytes
            best_quality = quality
        else:
            current_diff = abs(len(best_result) - target_bytes)
            new_diff = abs(result_size - target_bytes)
            if new_diff < current_diff:
                best_result = result_bytes
                best_quality = quality

        # Prevent infinite loop when bounds converge
        if low_quality >= high_quality:
            break

    if best_result is None:
        raise ValueError("Compression failed: unable to generate valid output")

    final_size = len(best_result)
    compression_time = time.time() - start_time

    # Check if result is within acceptable range
    if not (min_bytes <= final_size <= max_bytes):
        print(
            f"[WARNING] Final size {final_size/1024:.2f}KB outside tolerance "
            f"[{min_bytes/1024:.2f}, {max_bytes/1024:.2f}]KB. "
            f"Best effort with quality={best_quality}"
        )

    metadata = {
        "target_size_kb": target_size_kb,
        "final_size_kb": round(final_size / 1024, 2),
        "final_size_bytes": final_size,
        "quality_used": best_quality,
        "output_format": output_format,
        "iterations": iterations,
        "compression_time_seconds": round(compression_time, 3),
        "within_tolerance": min_bytes <= final_size <= max_bytes,
    }

    return best_result, metadata


def _compress_png(
    image: Image.Image,
    target_bytes: int,
    tolerance: float,
) -> Tuple[bytes, Dict[str, Any]]:
    """
    Compress PNG using compression level (0-9).

    PNG compression is less predictable than JPEG/WebP,
    so we use a simpler linear search.
    """
    start_time = time.time()
    min_bytes = target_bytes * (1 - tolerance)
    max_bytes = target_bytes * (1 + tolerance)

    best_result = None
    best_level = None
    iterations = 0

    # Try compression levels from 6 to 9 (best compression)
    for level in [6, 7, 8, 9]:
        iterations += 1
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", optimize=True, compress_level=level)
        result_bytes = buffer.getvalue()
        result_size = len(result_bytes)

        if min_bytes <= result_size <= max_bytes:
            best_result = result_bytes
            best_level = level
            break

        if best_result is None or abs(result_size - target_bytes) < abs(len(best_result) - target_bytes):
            best_result = result_bytes
            best_level = level

    # If still too large, try converting to JPEG
    if best_result and len(best_result) > max_bytes * 2:
        print("[INFO] PNG too large, falling back to JPEG compression")
        return _fallback_to_jpeg(image, target_bytes, tolerance)

    compression_time = time.time() - start_time

    metadata = {
        "target_size_kb": round(target_bytes / 1024, 2),
        "final_size_kb": round(len(best_result) / 1024, 2),
        "final_size_bytes": len(best_result),
        "compression_level": best_level,
        "output_format": "PNG",
        "iterations": iterations,
        "compression_time_seconds": round(compression_time, 3),
        "within_tolerance": min_bytes <= len(best_result) <= max_bytes,
    }

    return best_result, metadata


def _fallback_to_jpeg(
    image: Image.Image,
    target_bytes: int,
    tolerance: float,
) -> Tuple[bytes, Dict[str, Any]]:
    """Fallback to JPEG when PNG cannot meet size requirements."""
    if image.mode in ("RGBA", "LA", "P"):
        # Create white background for transparency
        background = Image.new("RGB", image.size, (255, 255, 255))
        if image.mode == "P":
            image = image.convert("RGBA")
        background.paste(image, mask=image.split()[-1] if image.mode == "RGBA" else None)
        image = background
    elif image.mode != "RGB":
        image = image.convert("RGB")

    return compress_to_target_size(image, round(target_bytes / 1024), "JPEG")


def process_image_pipeline(
    file_bytes: bytes,
    filename: str,
    target_width: int,
    target_height: int,
    target_size_kb: int,
    output_format: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Complete image processing pipeline.

    Args:
        file_bytes: Raw image bytes
        filename: Original filename
        target_width: Target width in pixels
        target_height: Target height in pixels
        target_size_kb: Target file size in KB
        output_format: Optional output format override

    Returns:
        Dict with processed image data and metadata
    """
    pipeline_start = time.time()

    # Step 1: Validate input
    validation = validate_image(file_bytes, filename)

    # Step 2: Load image
    input_image = Image.open(io.BytesIO(file_bytes))

    # Step 3: Determine output format
    if output_format:
        out_format = output_format.upper()
    else:
        ext = Path(filename).suffix.lower()
        format_map = {
            ".jpg": "JPEG",
            ".jpeg": "JPEG",
            ".png": "PNG",
            ".webp": "WEBP",
        }
        out_format = format_map.get(ext, "JPEG")

    # Step 4: Upscale
    upscaled_image, upscale_metadata = upscale_image(
        input_image, target_width, target_height
    )

    # Step 5: Compress to target size
    compressed_bytes, compression_metadata = compress_to_target_size(
        upscaled_image, target_size_kb, out_format
    )

    total_time = time.time() - pipeline_start

    # Compile final metadata
    result = {
        "success": True,
        "validation": validation,
        "upscale_metadata": upscale_metadata,
        "compression_metadata": compression_metadata,
        "output_format": out_format,
        "total_processing_time_seconds": round(total_time, 3),
        "image_data": compressed_bytes,
    }

    return result
