import os

from pydantic import BaseModel


class Settings(BaseModel):
    buffer_capacity: int = 100_000
    episode_registry_max: int = 100_000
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

    registry_raw = os.getenv("EPISODE_REGISTRY_MAX", "100000")
    try:
        registry_max = int(registry_raw)
    except ValueError:
        raise ValueError(
            f"EPISODE_REGISTRY_MAX must be an integer, got {registry_raw!r}"
        ) from None
    if not 1 <= registry_max <= 1_000_000:
        raise ValueError("EPISODE_REGISTRY_MAX must be between 1 and 1000000")

    return Settings(
        buffer_capacity=capacity,
        episode_registry_max=registry_max,
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
    )


settings = _load()
