"""Fail-first tests for the per-model MLX buffer-cache limit.

MLX keeps freed buffers in a cache for reuse and does not return them to the
system on its own. One 1024x1024 Z-Image-Turbo generation left the model's
subprocess at a 49 GB footprint, 44 GB of it cache, until the next request.
``mlx_cache_limit_gb`` caps that cache for one model's process.
"""

from __future__ import annotations

import importlib
from pathlib import Path
import sys
import types
from typing import Any

from click.testing import CliRunner
import mlx.core as mx
import pytest

from app.config import MLXServerConfig, ModelEntryConfig, load_config_from_yaml
from app.core.mlx_memory import apply_mlx_cache_limit

GB = 1024**3


def _load_cli_module(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Import ``app.cli`` with a lightweight ``app.main`` stub."""

    fake_main = types.ModuleType("app.main")
    fake_mflux = types.ModuleType("app.models.mflux")

    async def _placeholder_start(_config: Any) -> None:
        return None

    async def _placeholder_start_multi(_config: Any) -> None:
        return None

    fake_main.start = _placeholder_start
    fake_main.start_multi = _placeholder_start_multi
    fake_mflux.IMAGE_CONFIG_NAMES = ()
    monkeypatch.setitem(sys.modules, "app.main", fake_main)
    monkeypatch.setitem(sys.modules, "app.models.mflux", fake_mflux)
    monkeypatch.delitem(sys.modules, "app.cli", raising=False)
    cli_module = importlib.import_module("app.cli")
    return importlib.reload(cli_module)


def test_yaml_entry_reads_mlx_cache_limit_gb(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n"
        "  - model_path: Tongyi-MAI/Z-Image-Turbo\n"
        "    model_type: image-generation\n"
        "    config_name: z-image-turbo\n"
        "    mlx_cache_limit_gb: 2\n"
    )

    config = load_config_from_yaml(str(config_path))

    assert config.models[0].mlx_cache_limit_gb == 2


def test_mlx_cache_limit_is_unset_by_default() -> None:
    entry = ModelEntryConfig(model_path="dummy-model")

    assert entry.mlx_cache_limit_gb is None


@pytest.mark.parametrize("limit_gb", [-1, -0.5])
def test_negative_mlx_cache_limit_is_rejected(limit_gb: float) -> None:
    with pytest.raises(ValueError, match="mlx_cache_limit_gb"):
        ModelEntryConfig(model_path="dummy-model", mlx_cache_limit_gb=limit_gb)


def test_single_model_config_carries_mlx_cache_limit_to_its_entry() -> None:
    config = MLXServerConfig(model_path="dummy-model", mlx_cache_limit_gb=2.5)

    assert config.to_model_entry_config().mlx_cache_limit_gb == 2.5


def test_launch_flag_reaches_the_model_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    cli_module = _load_cli_module(monkeypatch)
    captured: dict[str, Any] = {}

    async def _fake_start_multi(config: Any) -> None:
        captured["config"] = config

    monkeypatch.setattr(cli_module, "start_multi", _fake_start_multi)

    result = CliRunner().invoke(
        cli_module.cli,
        ["launch", "--model-path", "dummy-model", "--mlx-cache-limit-gb", "2"],
    )

    assert result.exit_code == 0, result.output
    assert captured["config"].models[0].mlx_cache_limit_gb == 2


@pytest.mark.parametrize(("limit_gb", "expected_bytes"), [(2, 2 * GB), (0.5, GB // 2), (0, 0)])
def test_apply_sets_the_mlx_cache_limit_in_bytes(
    monkeypatch: pytest.MonkeyPatch, limit_gb: float, expected_bytes: int
) -> None:
    calls: list[int] = []
    monkeypatch.setattr(mx, "set_cache_limit", lambda limit: calls.append(limit) or 0)

    apply_mlx_cache_limit(limit_gb)

    assert calls == [expected_bytes]


def test_apply_leaves_mlx_default_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    monkeypatch.setattr(mx, "set_cache_limit", lambda limit: calls.append(limit) or 0)

    apply_mlx_cache_limit(None)

    assert calls == []
