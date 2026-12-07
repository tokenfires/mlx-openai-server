"""MLX memory settings applied to the process that runs one model."""

from __future__ import annotations

from loguru import logger

_BYTES_PER_GB = 1024**3


def apply_mlx_cache_limit(limit_gb: float | None) -> None:
    """Cap MLX's buffer cache for this process, when a limit is configured.

    MLX keeps freed buffers in a cache for reuse and does not return them to
    the system on its own. A model that allocates large intermediates holds
    its peak working set until the process exits: one 1024x1024 Z-Image-Turbo
    generation left a 49 GB footprint, 44 GB of it cache. With a limit, MLX
    frees buffers beyond it as they're released. The setting is process-wide,
    and each model runs in its own process, so it applies to that model only.

    Parameters
    ----------
    limit_gb : float | None
        Cache limit in GB (0 disables the cache). ``None`` keeps MLX's default.
    """
    if limit_gb is None:
        return

    import mlx.core as mx  # noqa: PLC0415

    mx.set_cache_limit(int(limit_gb * _BYTES_PER_GB))
    logger.info(f"MLX cache limit set to {limit_gb} GB")
