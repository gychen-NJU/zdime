# -*- coding: utf-8 -*-
"""Thin wrapper around CuSP's analytic Milne-Eddington forward model.

CuSP (https://github.com/gychen-NJU/CuSP) is used read-only; set
``ZDIME_CUSP_SRC`` or pass ``cusp_src`` to point at ``CuSP/src``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch


def default_cusp_src() -> str:
    env = os.environ.get("ZDIME_CUSP_SRC", "")
    if env:
        return env
    here = Path(__file__).resolve()
    # lib/zdime/meforward.py -> 005_me_zdi_inversion/data/CuSP/src
    cand = here.parents[2] / "data" / "CuSP" / "src"
    return str(cand)


class CuSPME:
    """Batched analytic ME Stokes synthesis (I, Q, U, V)."""

    def __init__(self, wave_nm, lande_g: float, lambda0_nm: float, wing_nm: float,
                 cusp_src: str | None = None, device: str = "cpu",
                 dtype=torch.float32):
        src = cusp_src or default_cusp_src()
        if src not in sys.path:
            sys.path.insert(0, src)
        from CuSP import MEForward  # noqa: E402  (import after path setup)

        self.device = torch.device(device)
        self.dtype = dtype
        self.wave_nm = np.asarray(wave_nm, dtype=np.float64)
        self.lambda0_nm = float(lambda0_nm)
        self.lande_g = float(lande_g)
        self.wing_nm = float(wing_nm)
        self._wave = torch.as_tensor(self.wave_nm, dtype=dtype, device=self.device)
        self._fwd = MEForward(self._wave, landeG=self.lande_g,
                              lambda0=self.lambda0_nm, wing=self.wing_nm)

    # ------------------------------------------------------------------ #
    def __call__(self, Dlambda_D, v_los, eta0, S10, a_damp, Bmag, theta, phi):
        """All inputs broadcastable to ``(N, 1)``; returns ``(4, N, n_lambda)``."""
        out = self._fwd(Dlambda_D, v_los, eta0, S10, a_damp, Bmag, theta, phi)
        return out

    @property
    def n_lambda(self) -> int:
        return int(self.wave_nm.size)
