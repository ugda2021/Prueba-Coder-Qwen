"""
Configuration module for the Image Upscaling Service.

All settings are loaded from environment variables with sensible defaults.
No hardcoded paths or credentials.
"""

from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Optional
import os


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # API Settings
    API_HOST: str = Field(default="0.0.0.0", description="Host to bind the API server")
    API_PORT: int = Field(default=8000, description="Port to bind the API server")
    API_TITLE: str = Field(default="Image Upscaling Service", description="API title for OpenAPI")
    API_VERSION: str = Field(default="1.0.0", description="API version")

    # File Upload Limits
    MAX_UPLOAD_SIZE_MB: int = Field(default=50, description="Maximum upload size in MB")
    MAX_UPLOAD_SIZE_BYTES: int = Field(default=50 * 1024 * 1024, description="Maximum upload size in bytes")
    ALLOWED_EXTENSIONS: set = Field(default={"jpg", "jpeg", "png", "webp"}, description="Allowed file extensions")
    ALLOWED_MIME_TYPES: set = Field(
        default={"image/jpeg", "image/png", "image/webp"}, description="Allowed MIME types"
    )

    # Image Processing Limits
    MIN_DIMENSION: int = Field(default=64, description="Minimum allowed dimension")
    MAX_DIMENSION: int = Field(default=4096, description="Maximum allowed dimension after upscaling")
    MAX_UPSCALE_FACTOR: float = Field(default=8.0, description="Maximum upscaling factor")

    # Compression Settings
    COMPRESSION_MAX_ITERATIONS: int = Field(default=15, description="Max iterations for compression loop")
    COMPRESSION_TOLERANCE: float = Field(default=0.05, description="Tolerance for target size (±5%)")
    MIN_QUALITY: int = Field(default=1, description="Minimum JPEG/WebP quality")
    MAX_QUALITY: int = Field(default=100, description="Maximum JPEG/WebP quality")

    # Celery & Redis
    CELERY_BROKER_URL: str = Field(default="redis://redis:6379/0", description="Celery broker URL")
    CELERY_RESULT_BACKEND: str = Field(default="redis://redis:6379/0", description="Celery result backend")
    TASK_TIMEOUT_SECONDS: int = Field(default=300, description="Task timeout in seconds")

    # Storage
    TEMP_DIR: str = Field(default="/tmp/image_upscaler", description="Temporary directory for processing")
    CLEANUP_ON_START: bool = Field(default=True, description="Clean temp dir on startup")

    # Alibaba Cloud OSS (Optional)
    OSS_ENABLED: bool = Field(default=False, description="Enable Alibaba Cloud OSS storage")
    OSS_ENDPOINT: Optional[str] = Field(default=None, description="OSS endpoint URL")
    OSS_ACCESS_KEY_ID: Optional[str] = Field(default=None, description="OSS access key ID")
    OSS_ACCESS_KEY_SECRET: Optional[str] = Field(default=None, description="OSS access key secret")
    OSS_BUCKET_NAME: Optional[str] = Field(default=None, description="OSS bucket name")
    OSS_EXPIRATION_HOURS: int = Field(default=24, description="OSS URL expiration in hours")

    # GPU Settings
    FORCE_CPU: bool = Field(default=False, description="Force CPU usage even if GPU is available")
    MODEL_DEVICE: Optional[str] = Field(default=None, description="Override device (cuda/cpu)")

    # Logging
    LOG_LEVEL: str = Field(default="INFO", description="Logging level")
    LOG_FORMAT: str = Field(default="json", description="Logging format (json/text)")

    # Metrics
    METRICS_ENABLED: bool = Field(default=True, description="Enable Prometheus metrics")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True


# Global settings instance
settings = Settings()


def get_settings() -> Settings:
    """Get the global settings instance."""
    return settings
