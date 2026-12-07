import os

from pydantic import BaseModel


class Settings(BaseModel):
    buffer_capacity: int = 100_000
    host: str = "0.0.0.0"
    port: int = 8000


def _load() -> Settings:
    raw = os.getenv("BUFFER_CAPACITY", "100000")
    try:
        capacity = int(raw)
    except ValueError:
        raise ValueError(f"BUFFER_CAPACITY must be an integer, got {raw!r}") from None
    if not 1 <= capacity <= 100_000:
        raise ValueError("BUFFER_CAPACITY must be between 1 and 100000")
    return Settings(
        buffer_capacity=capacity,
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
    )


settings = _load()
