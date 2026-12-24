"""PVNet source code."""

from pvnet.musa_accelerator import (
    MUSAAccelerator,
    patch_zarr_v2_metadata_compat,
    register_musa_accelerator,
)

register_musa_accelerator()
patch_zarr_v2_metadata_compat()

__all__ = ["MUSAAccelerator", "register_musa_accelerator"]
