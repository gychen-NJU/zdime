# -*- coding: utf-8 -*-
"""zdime — ME-atmosphere (Milne–Eddington) ZDI forward modelling.

Public API
----------
    from zdime import (StarConfig, GridConfig, LineConfig, AtmosphereConfig,
                       ForwardConfig, ZDIMEForward, equal_area_grid)

The package wraps CuSP's ``MEForward`` (analytic Unno–Rachkovsky synthesis) and
adds the ZDI ingredients: spherical-harmonic potential field, stellar grid,
rotation geometry, disk integration and phase-resolved spectra.
"""

from .config import (StarConfig, GridConfig, LineConfig, AtmosphereConfig,
                     ForwardConfig)
from .grid import StarGrid, equal_area_grid

__version__ = "0.1.0"
__all__ = [
    "StarConfig", "GridConfig", "LineConfig", "AtmosphereConfig", "ForwardConfig",
    "StarGrid", "equal_area_grid", "ZDIMEForward",
]


def __getattr__(name):  # lazy import so that CuSP is only needed for forward runs
    if name == "ZDIMEForward":
        from .model import ZDIMEForward
        return ZDIMEForward
    raise AttributeError(name)
