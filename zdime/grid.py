# -*- coding: utf-8 -*-
"""Stellar surface grid, following ZDIpy ``geometryStellar.starGrid``.

A grid with ``n_theta`` rings uses ``round(2*n_theta*sin(theta))`` longitude
points in each ring, giving approximately equal-area cells.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:  # torch optional at import time
    import torch
except Exception:  # pragma: no cover
    torch = None


@dataclass
class StarGrid:
    clat: np.ndarray   # (N,) colatitude, 0 at north pole
    lon: np.ndarray    # (N,) longitude, right-handed, 0..2pi
    area: np.ndarray   # (N,) cell area in units of R^2 (sum = 4*pi)
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray

    @property
    def n(self) -> int:
        return int(self.clat.size)

    def to(self, device="cpu", dtype=None):
        """Return a shallow copy with torch tensors on ``device``."""
        if torch is None:
            raise RuntimeError("torch is required for StarGrid.to()")
        dtype = dtype or torch.float64
        return StarGrid(*[torch.as_tensor(getattr(self, k), device=device, dtype=dtype)
                          for k in ("clat", "lon", "area", "x", "y", "z")])


def equal_area_grid(n_theta: int = 30) -> StarGrid:
    """Build the ZDIpy-style approximate equal-area grid."""
    n_theta = int(n_theta)
    if n_theta < 2:
        raise ValueError("n_theta must be >= 2")
    clat, lon, area = [], [], []
    d_clat = np.pi / n_theta
    for i in range(n_theta):
        th = np.pi * (i + 0.5) / n_theta
        n_phi = max(1, int(round(2 * n_theta * np.sin(th))))
        d_phi = 2.0 * np.pi / n_phi
        # exact spherical area of the ring segment: dphi * (cos(th-dth/2) - cos(th+dth/2))
        a = d_phi * (np.cos(th - 0.5 * d_clat) - np.cos(th + 0.5 * d_clat))
        for j in range(n_phi):
            clat.append(th)
            lon.append((j + 0.5) * d_phi)
            area.append(a)
    clat = np.asarray(clat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    area = np.asarray(area, dtype=np.float64)
    g = StarGrid(
        clat=clat, lon=lon, area=area,
        x=np.sin(clat) * np.cos(lon),
        y=np.sin(clat) * np.sin(lon),
        z=np.cos(clat),
    )
    if abs(area.sum() - 4 * np.pi) > 1e-9:
        raise AssertionError(f"grid area sum {area.sum()} != 4*pi")
    return g
