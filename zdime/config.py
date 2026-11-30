# -*- coding: utf-8 -*-
"""Configuration dataclasses for the ME-ZDI forward model.

All quantities are SI unless a name says otherwise; wavelengths in nm,
magnetic field in G, velocities in km/s at the user-facing boundaries.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Optional, Sequence

R_SUN_M = 6.96e8
DAY_S = 86400.0
C_KMS = 299792.458
C_M_S = 2.99792458e8
K_B = 1.380649e-23
M_U = 1.66053906660e-27


@dataclass
class StarConfig:
    """Stellar rotation and orientation."""

    radius_m: float = R_SUN_M
    period_s: float = DAY_S
    inc_deg: float = 90.0

    @property
    def v_eq_m_s(self) -> float:
        return 2.0 * math.pi * self.radius_m / self.period_s

    @property
    def v_eq_kms(self) -> float:
        return self.v_eq_m_s / 1e3

    @property
    def inc_rad(self) -> float:
        return math.radians(self.inc_deg)


@dataclass
class GridConfig:
    """ZDIpy-style approximate equal-area grid: ``n_theta`` latitude rings."""

    n_theta: int = 60


@dataclass
class LineConfig:
    """Spectral line and wavelength sampling."""

    lambda0_nm: float = 630.25          # Fe I 6302.5 A
    lande_g: float = 2.5                # effective Lande factor
    ar: float = 55.85                   # relative atomic mass (informational; CuSP uses its own)
    n_lambda: int = 128
    window_v_kms: Optional[float] = None  # None -> 1.2 * v_eq * sin(i)
    temp_k: float = 5800.0              # used to compute the thermal Doppler width
    microturb_kms: float = 1.0
    limb_dark_coeff: float = 0.66       # linear limb-darkening coefficient eta

    def velocity_window_kms(self, star: StarConfig) -> float:
        if self.window_v_kms is not None:
            return float(self.window_v_kms)
        v = 1.2 * star.v_eq_kms * math.sin(star.inc_rad)
        return max(v, 20.0)

    def doppler_width_nm(self) -> float:
        """Thermal + microturbulent Doppler width Dlambda_D in nm."""
        v_th = math.sqrt(2.0 * K_B * self.temp_k / (self.ar * M_U))
        v_tot = math.sqrt(v_th ** 2 + (self.microturb_kms * 1e3) ** 2)
        return self.lambda0_nm * v_tot / C_M_S

    def wavelength_grid_nm(self, star: StarConfig) -> "list[float]":
        """Observer-frame wavelengths covering +/- window around lambda0."""
        v = self.velocity_window_kms(star) * 1e3
        lo, hi = -v, v
        n = self.n_lambda
        return [self.lambda0_nm * (1.0 + (lo + (hi - lo) * i / (n - 1)) / C_M_S) for i in range(n)]


@dataclass
class AtmosphereConfig:
    """Global (single-valued) ME atmosphere parameters."""

    Dlambda_D_nm: Optional[float] = None   # None -> from LineConfig (T, microturbulence)
    eta0: float = 10.0
    S10: float = 1.0
    a_damp: float = 0.5


@dataclass
class ForwardConfig:
    """Forward-model / runtime configuration."""

    lmax: int = 10
    phases: Sequence[float] = tuple(i / 16.0 for i in range(16))
    batch_size: int = 16384
    device: str = "auto"          # "auto" | "cpu" | "cuda" | "cuda:0"
    dtype: str = "float32"        # CuSP working precision
    cusp_src: str = ""            # empty -> auto-detect ../data/CuSP/src

    def phase_array(self):
        import numpy as np
        return np.asarray(list(self.phases), dtype=np.float64)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["phases"] = list(self.phases)
        return d
