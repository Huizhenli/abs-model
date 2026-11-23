"""Collateral assets: the things loans are secured by."""
from .assets import (
    Asset,
    AssetKind,
    Car,
    PrimaryHome,
    VacationHome,
    ASSET_PARAMS,
    AssetParams,
)

__all__ = [
    "Asset", "AssetKind", "Car", "PrimaryHome", "VacationHome",
    "ASSET_PARAMS", "AssetParams",
]
