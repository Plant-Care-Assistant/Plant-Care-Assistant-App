from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_IMAGE = "1,01e49b6671"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    db_url: str = Field(validation_alias="DATABASE_URL")
    blob_url: str = Field(validation_alias="BLOBSTORAGE_URL")
    blob_backend_url: str = Field(
        default="100.100.1.1:8333",
        validation_alias="BLOBSTORAGE_BACKEND_URL",
    )
    jwt_secret: str = Field(validation_alias="JWT_SECRET")
    # Prod serves blobs via nginx X-Accel-Redirect (efficient, offloaded).
    # Dev has no nginx, so the API must stream the bytes itself; enable via
    # SERVE_BLOB_INLINE=true in the dev compose.
    serve_blob_inline: bool = Field(
        default=False,
        validation_alias="SERVE_BLOB_INLINE",
    )


settings = Settings()  # type: ignore[reportMissingParameterType]
