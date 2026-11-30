# -*- coding: utf-8 -*-
"""Spectral sampling helpers (wavelength grid and continuum reference)."""

from __future__ import annotations

import numpy as np

from .config import LineConfig, StarConfig, C_M_S


def wavelength_grid(star: StarConfig, line: LineConfig) -> np.ndarray:
    """Observer-frame wavelength grid [nm], uniform in velocity, centred on lambda0."""
    v = line.velocity_window_kms(star) * 1e3
    n = int(line.n_lambda)
    vv = np.linspace(-v, v, n)
    return line.lambda0_nm * (1.0 + vv / C_M_S)


def wing_wavelength(lambda0_nm: float, offset_kms: float = 600.0) -> float:
    """Continuum reference wavelength, far from the line core (default -600 km/s)."""
    return float(lambda0_nm * (1.0 - offset_kms * 1e3 / C_M_S))


def velocity_axis_kms(wave_nm: np.ndarray, lambda0_nm: float) -> np.ndarray:
    """Convert wavelengths to Doppler velocity [km/s] relative to lambda0."""
    return (np.asarray(wave_nm) / lambda0_nm - 1.0) * C_M_S / 1e3
