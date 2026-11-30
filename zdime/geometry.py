# -*- coding: utf-8 -*-
"""Viewing geometry: line of sight, visibility, limb darkening, projected velocity.

Conventions (ZDIpy ``geometryStellar``): the map is fixed in the rotating frame
and the observer's view vector rotates::

    view(phase) = (sin i cos(-2*pi*phase), sin i sin(-2*pi*phase), cos i)

``view`` points **from the star to the observer**, so a cell is visible when
``r_hat . view > 0`` and the line-of-sight velocity (positive = receding) is
``v_los = -(view . v_rot)`` with ``v_rot = Omega z_hat x r`` (unit equatorial
speed).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PhaseView:
    phase: float
    view: np.ndarray       # (3,)
    e1: np.ndarray         # (3,) sky reference axis (projected rotation axis)
    e2: np.ndarray         # (3,) = view x e1
    visible: np.ndarray    # (N,) bool
    mu: np.ndarray         # (N,) cos(angle between normal and view), 0 on far side
    v_los_kms: np.ndarray  # (N,) line-of-sight velocity, +receding
    weight: np.ndarray     # (N,) area * mu * limb_darkening * visible


def view_vector(inc_rad: float, phase: float) -> np.ndarray:
    """Unit vector from the star towards the observer."""
    c = -2.0 * np.pi * float(phase)
    return np.array([np.sin(inc_rad) * np.cos(c),
                     np.sin(inc_rad) * np.sin(c),
                     np.cos(inc_rad)], dtype=np.float64)


def sky_basis(view: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sky frame (e1, e2) perpendicular to ``view``.

    e1 is the stellar rotation axis projected on the sky (``+Q`` reference),
    e2 = view x e1.  The same basis is used by **all** cells, so Stokes Q/U can
    be summed coherently over the disk.
    """
    view = np.asarray(view, dtype=np.float64)
    view = view / np.linalg.norm(view)
    z = np.array([0.0, 0.0, 1.0])
    e1 = z - np.dot(z, view) * view
    norm = np.linalg.norm(e1)
    if norm < 1e-12:              # pole-on view: rotation axis along the LOS
        e1 = np.array([1.0, 0.0, 0.0]) - view[0] * view
        norm = np.linalg.norm(e1)
    e1 = e1 / norm
    e2 = np.cross(view, e1)
    return e1, e2


def phase_view(grid, star, phase: float, limb_dark_coeff: float = 0.66) -> PhaseView:
    """Visibility, mu, v_los and quadrature weights for one rotation phase.

    ``grid`` is a :class:`zdime.grid.StarGrid` (numpy arrays).
    """
    view = view_vector(star.inc_rad, phase)
    e1, e2 = sky_basis(view)

    dot = grid.x * view[0] + grid.y * view[1] + grid.z * view[2]
    visible = dot > 0.0
    mu = np.clip(dot, 0.0, 1.0)

    # rotation velocity (unit equatorial speed): v = z_hat x r
    vx = -grid.y
    vy = grid.x
    v_los = -(view[0] * vx + view[1] * vy) * star.v_eq_kms

    limb = 1.0 - limb_dark_coeff + limb_dark_coeff * mu
    weight = grid.area * mu * limb * visible.astype(np.float64)

    return PhaseView(phase=float(phase), view=view, e1=e1, e2=e2,
                     visible=visible, mu=mu, v_los_kms=v_los, weight=weight)


def analytic_vlos(star, clat: np.ndarray, lon: np.ndarray, phase: float = 0.0) -> np.ndarray:
    """ZDI formula v_los = v_eq sin i sin(theta) sin(phi) at phase 0.

    Generalised by the view rotation: sin(phi + 2*pi*phase).
    """
    ang = lon + 2.0 * np.pi * float(phase)
    return star.v_eq_kms * np.sin(star.inc_rad) * np.sin(clat) * np.sin(ang)
