"""
Optional Alibaba Cloud OSS storage module.

This module is desacoplado (decoupled) and only imported when OSS is enabled.
Provides upload, download URL generation, and lifecycle management.
"""

import os
from typing import Dict, Any, Optional
from pathlib import Path

from app.config import settings


def upload_to_oss(file_path: str, object_name: str) -> Dict[str, Any]:
    """
    Upload file to Alibaba Cloud OSS.

    Args:
        file_path: Local path to the file
        object_name: Name for the object in OSS bucket

    Returns:
        Dict with upload result including URL

    Raises:
        Exception: If upload fails
    """
    import oss2

    # Initialize auth and bucket
    auth = oss2.Auth(
        settings.OSS_ACCESS_KEY_ID,
        settings.OSS_ACCESS_KEY_SECRET,
    )

    bucket = oss2.Bucket(
        auth,
        settings.OSS_ENDPOINT,
        settings.OSS_BUCKET_NAME,
        connect_timeout=10,
    )

    # Upload file
    with open(file_path, "rb") as f:
        bucket.put_object(object_name, f)

    # Generate signed URL with expiration
    url = bucket.sign_url(
        "GET",
        object_name,
        settings.OSS_EXPIRATION_HOURS * 3600,  # Convert to seconds
    )

    return {
        "success": True,
        "object_name": object_name,
        "bucket": settings.OSS_BUCKET_NAME,
        "url": url,
        "expiration_hours": settings.OSS_EXPIRATION_HOURS,
    }


def delete_from_oss(object_name: str) -> Dict[str, Any]:
    """
    Delete object from OSS bucket.

    Args:
        object_name: Name of the object to delete

    Returns:
        Dict with deletion result
    """
    import oss2

    auth = oss2.Auth(
        settings.OSS_ACCESS_KEY_ID,
        settings.OSS_ACCESS_KEY_SECRET,
    )

    bucket = oss2.Bucket(
        auth,
        settings.OSS_ENDPOINT,
        settings.OSS_BUCKET_NAME,
        connect_timeout=10,
    )

    result = bucket.delete_object(object_name)

    return {
        "success": result.status == 204,
        "object_name": object_name,
        "status_code": result.status,
    }


def get_oss_url(object_name: str, expiration_hours: Optional[int] = None) -> str:
    """
    Generate signed URL for OSS object.

    Args:
        object_name: Name of the object
        expiration_hours: URL validity period (default from settings)

    Returns:
        Signed URL string
    """
    import oss2

    if expiration_hours is None:
        expiration_hours = settings.OSS_EXPIRATION_HOURS

    auth = oss2.Auth(
        settings.OSS_ACCESS_KEY_ID,
        settings.OSS_ACCESS_KEY_SECRET,
    )

    bucket = oss2.Bucket(
        auth,
        settings.OSS_ENDPOINT,
        settings.OSS_BUCKET_NAME,
        connect_timeout=10,
    )

    return bucket.sign_url("GET", object_name, expiration_hours * 3600)


def check_oss_connection() -> bool:
    """
    Test OSS connection and bucket accessibility.

    Returns:
        True if connection successful, False otherwise
    """
    import oss2

    try:
        auth = oss2.Auth(
            settings.OSS_ACCESS_KEY_ID,
            settings.OSS_ACCESS_KEY_SECRET,
        )

        bucket = oss2.Bucket(
            auth,
            settings.OSS_ENDPOINT,
            settings.OSS_BUCKET_NAME,
            connect_timeout=5,
        )

        # Try to list objects (minimal permission test)
        bucket.list_objects(prefix="", max_keys=1)
        return True

    except Exception as e:
        print(f"[WARNING] OSS connection check failed: {e}")
        return False
