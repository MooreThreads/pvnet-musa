"""MUSA (Moore Threads GPU) device utilities and PyTorch Lightning Accelerator."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any, Optional, Union

import torch
from lightning.fabric.accelerators.registry import _AcceleratorRegistry
from lightning.fabric.utilities.types import _DEVICE
from lightning.pytorch.accelerators import Accelerator, AcceleratorRegistry
from lightning.pytorch.strategies import SingleDeviceStrategy
from lightning.pytorch.trainer.connectors import accelerator_connector as _pl_accel_connector
from lightning.pytorch.utilities.exceptions import MisconfigurationException
from typing_extensions import override

_log = logging.getLogger(__name__)


def _ensure_torch_musa_imported() -> bool:
    """Import torch_musa if installed so ``torch.musa`` is registered."""
    if hasattr(torch, "musa"):
        return True
    try:
        import torch_musa  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch, "musa")


def is_musa_available() -> bool:
    """Return True if a Moore Threads MUSA GPU is available."""
    return _ensure_torch_musa_imported() and bool(torch.musa.is_available())


def num_musa_devices() -> int:
    """Return the number of available MUSA GPUs (0 if unavailable)."""
    if not _ensure_torch_musa_imported():
        return 0
    try:
        return int(torch.musa.device_count())
    except Exception:
        return 0


def available_gpu_count() -> int:
    """Return the number of available GPUs across CUDA and MUSA backends."""
    cuda_count = int(torch.cuda.device_count()) if hasattr(torch, "cuda") else 0
    if cuda_count > 0:
        return cuda_count
    return num_musa_devices()


def _parse_musa_devices(devices: Union[int, str, list[int]]) -> Optional[list[int]]:
    """Parse ``Trainer(devices=...)`` specifications into MUSA device indices."""
    total = num_musa_devices()
    if isinstance(devices, str):
        stripped = devices.strip()
        if stripped == "auto":
            return list(range(total)) if total > 0 else None
        if stripped.startswith("-"):
            val = int(stripped)
            if val == -1:
                return list(range(total))
            raise MisconfigurationException(f"Invalid MUSA devices specification: {devices!r}")
        if "," in stripped:
            parts = [p.strip() for p in stripped.split(",") if p.strip() != ""]
            parsed = [int(p) for p in parts]
        else:
            count = int(stripped)
            parsed = list(range(count))
    elif isinstance(devices, int):
        if devices == -1:
            parsed = list(range(total))
        elif devices <= 0:
            raise MisconfigurationException(f"Invalid MUSA devices count: {devices}")
        else:
            parsed = list(range(devices))
    elif isinstance(devices, (list, tuple)):
        parsed = [int(d) for d in devices]
    else:
        raise MisconfigurationException(f"Unsupported MUSA devices specification: {devices!r}")

    if not parsed:
        raise MisconfigurationException("At least one MUSA device must be selected.")
    for idx in parsed:
        if idx < 0 or (total > 0 and idx >= total):
            raise MisconfigurationException(
                f"Requested MUSA device index {idx}, but only {total} MUSA device(s) available."
            )
    return parsed


class MUSAAccelerator(Accelerator):
    """PyTorch Lightning Accelerator for Moore Threads MUSA GPUs (torch_musa)."""

    @override
    def setup_device(self, device: torch.device) -> None:
        if device.type != "musa":
            raise MisconfigurationException(f"Device should be MUSA GPU, got {device} instead")
        if not is_musa_available():
            raise MisconfigurationException("MUSA device requested but torch.musa is not available.")
        torch.musa.set_device(device)

    @override
    def get_device_stats(self, device: _DEVICE) -> dict[str, Any]:
        if is_musa_available() and hasattr(torch.musa, "memory_stats"):
            return torch.musa.memory_stats(device)
        return {}

    @override
    def teardown(self) -> None:
        if is_musa_available() and hasattr(torch.musa, "empty_cache"):
            torch.musa.empty_cache()

    @staticmethod
    @override
    def parse_devices(devices: Union[int, str, list[int]]) -> Optional[list[int]]:
        return _parse_musa_devices(devices)

    @staticmethod
    @override
    def get_parallel_devices(devices: list[int]) -> list[torch.device]:
        return [torch.device("musa", i) for i in devices]

    @staticmethod
    @override
    def auto_device_count() -> int:
        return num_musa_devices()

    @staticmethod
    @override
    def is_available() -> bool:
        return is_musa_available()

    @staticmethod
    @override
    def name() -> str:
        return "musa"

    @classmethod
    @override
    def register_accelerators(cls, accelerator_registry: _AcceleratorRegistry) -> None:
        if cls.name() not in accelerator_registry:
            accelerator_registry.register(
                cls.name(),
                cls,
                description=cls.__name__,
            )


_LIGHTNING_PATCHED = False


def register_musa_accelerator() -> None:
    """Register MUSAAccelerator with PyTorch Lightning and enable auto/gpu selection."""
    global _LIGHTNING_PATCHED
    _ensure_torch_musa_imported()
    MUSAAccelerator.register_accelerators(AcceleratorRegistry)

    if _LIGHTNING_PATCHED:
        return

    orig_select_auto = _pl_accel_connector._select_auto_accelerator

    def _select_auto_with_musa() -> str:
        chosen = orig_select_auto()
        if chosen == "cpu" and MUSAAccelerator.is_available():
            return "musa"
        return chosen

    _pl_accel_connector._select_auto_accelerator = _select_auto_with_musa

    orig_choose_gpu = _pl_accel_connector._AcceleratorConnector._choose_gpu_accelerator_backend

    @staticmethod
    def _choose_gpu_with_musa() -> str:
        try:
            return orig_choose_gpu()
        except MisconfigurationException:
            if MUSAAccelerator.is_available():
                return "musa"
            raise

    _pl_accel_connector._AcceleratorConnector._choose_gpu_accelerator_backend = _choose_gpu_with_musa

    orig_choose_strategy = _pl_accel_connector._AcceleratorConnector._choose_strategy

    def _choose_strategy_with_musa(self):
        if (
            self._num_nodes_flag <= 1
            and self._parallel_devices
            and len(self._parallel_devices) == 1
            and (
                isinstance(self._accelerator_flag, MUSAAccelerator)
                or self._accelerator_flag == "musa"
            )
        ):
            return SingleDeviceStrategy(device=self._parallel_devices[0])
        return orig_choose_strategy(self)

    _pl_accel_connector._AcceleratorConnector._choose_strategy = _choose_strategy_with_musa
    _LIGHTNING_PATCHED = True


def patch_zarr_v2_metadata_compat() -> None:
    """Expose ``Group.metadata.zarr_format`` when running with zarr 2.x on Python 3.10.

    ``ocf-data-sampler>=1.0.19`` accesses ``zarr.open(path).metadata.zarr_format`` (a zarr v3
    attribute), whereas zarr 3.x requires Python >=3.11. On Python 3.10 with zarr 2.x, providing
    a lightweight read-only ``metadata`` property preserves full TensorStore zarr2 compatibility.
    """
    try:
        import zarr
    except ImportError:
        return

    group_cls = getattr(getattr(zarr, "hierarchy", None), "Group", None)
    if group_cls is not None and not hasattr(group_cls, "metadata"):
        group_cls.metadata = property(
            lambda self: SimpleNamespace(zarr_format=getattr(self, "_version", 2))
        )
