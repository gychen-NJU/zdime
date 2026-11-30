# -*- coding: utf-8 -*-
"""Magnetic field vector -> CuSP/Milne-Eddington parameters.

CuSP's ``MEForward`` expects

* ``Bmag``  field strength [G],
* ``theta`` angle between **B and the line of sight** [rad],
* ``phi``   azimuth of B around the line of sight, measured from the +Q axis [rad].

The +Q axis is defined by the sky basis ``e1`` (projected stellar rotation axis),
shared by every surface cell so that Stokes Q/U can be summed coherently.
"""

from __future__ import annotations

import numpy as np


def field_to_me(Bvec: np.ndarray, view: np.ndarray, e1: np.ndarray, e2: np.ndarray,
                b_min: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """NumPy version.

    Parameters
    ----------
    Bvec : (3, N) Cartesian field in the stellar frame [G]
    view, e1, e2 : (3,) sky frame vectors in the same Cartesian frame
    b_min : fields weaker than this get theta=phi=0 (they are unpolarised anyway)

    Returns
    -------
    Bmag (N,), theta (N,), phi (N,) with phi in [0, 2*pi)
    """
    Bvec = np.asarray(Bvec, dtype=np.float64)
    Bmag = np.linalg.norm(Bvec, axis=0)
    bn = view @ Bvec
    b1 = e1 @ Bvec
    b2 = e2 @ Bvec

    safe = np.where(Bmag > b_min, Bmag, 1.0)
    theta = np.arccos(np.clip(bn / safe, -1.0, 1.0))
    phi = np.mod(np.arctan2(b2, b1), 2.0 * np.pi)

    weak = Bmag <= b_min
    theta = np.where(weak, 0.0, theta)
    phi = np.where(weak, 0.0, phi)
    return Bmag, theta, phi


def field_to_me_torch(Bvec, view, e1, e2, b_min: float = 1.0):
    """Torch version (differentiable w.r.t. ``Bvec``)."""
    import torch

    Bmag = torch.linalg.norm(Bvec, dim=0)
    bn = (view[:, None] * Bvec).sum(0)
    b1 = (e1[:, None] * Bvec).sum(0)
    b2 = (e2[:, None] * Bvec).sum(0)

    safe = torch.where(Bmag > b_min, Bmag, torch.ones_like(Bmag))
    theta = torch.arccos(torch.clamp(bn / safe, -1.0, 1.0))
    phi = torch.remainder(torch.atan2(b2, b1), 2.0 * np.pi)

    weak = Bmag <= b_min
    theta = torch.where(weak, torch.zeros_like(theta), theta)
    phi = torch.where(weak, torch.zeros_like(phi), phi)
    return Bmag, theta, phi
