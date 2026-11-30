# -*- coding: utf-8 -*-
"""End-to-end ME-ZDI forward model.

Pipeline (per rotation phase):

    alpha_lm --(spherical harmonics)-->  Br, Btheta, Bphi  on the stellar grid
            --(geometry)------------>  Bmag, theta_B, phi_B per cell (sky frame)
            --(CuSP MEForward)------>  local I, Q, U, V(lambda)
            --(disk integration)--->  observed I, Q, U, V(lambda; phase)

The potential-field assumption (``beta = alpha``, ``gamma = 0``) is the ZDIpy
``potential`` mode; the field is divergence- and curl-free.
"""

from __future__ import annotations

import numpy as np

from .config import (StarConfig, LineConfig, AtmosphereConfig, ForwardConfig,
                     GridConfig)
from .grid import equal_area_grid
from .sphharm import (build_basis, field_from_alpha, field_vectors, lm_table,
                      params_to_alpha, alpha_to_params)
from .geometry import phase_view
from .fieldframe import field_to_me_torch
from .spectral import wavelength_grid, wing_wavelength, velocity_axis_kms
from .meforward import CuSPME


def resolve_device(spec: str):
    import torch
    if spec == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return spec


class ZDIMEForward:
    """Differentiable ME-atmosphere ZDI forward model (forward only, for now)."""

    def __init__(self, star: StarConfig | None = None,
                 line: LineConfig | None = None,
                 atm: AtmosphereConfig | None = None,
                 fc: ForwardConfig | None = None,
                 grid: GridConfig | None = None,
                 cusp_src: str | None = None):
        import torch

        self.star = star or StarConfig()
        self.line = line or LineConfig()
        self.atm = atm or AtmosphereConfig()
        self.fc = fc or ForwardConfig()
        gc = grid or GridConfig()

        self.grid = equal_area_grid(gc.n_theta)
        self.basis_np = build_basis(self.fc.lmax, self.grid.clat, self.grid.lon)
        self.nlm = self.basis_np.nlm
        self.n_dof = self.basis_np.n_dof
        self.l, self.m = lm_table(self.fc.lmax)

        self.wave_nm = wavelength_grid(self.star, self.line)
        self.wing_nm = wing_wavelength(self.line.lambda0_nm)
        self.vel_kms = velocity_axis_kms(self.wave_nm, self.line.lambda0_nm)
        self.Dlambda_D_nm = (self.atm.Dlambda_D_nm
                             if self.atm.Dlambda_D_nm is not None
                             else self.line.doppler_width_nm())

        self.device = torch.device(resolve_device(self.fc.device))
        self.basis = {k: torch.as_tensor(getattr(self.basis_np, k), device=self.device)
                      for k in ("Y", "Z", "X")}

        # constant Cartesian-frame view geometry per phase
        self.views = []
        for ph in self.fc.phase_array():
            pv = phase_view(self.grid, self.star, ph, self.line.limb_dark_coeff)
            self.views.append(dict(
                phase=float(ph),
                view=torch.as_tensor(pv.view, device=self.device, dtype=torch.float64),
                e1=torch.as_tensor(pv.e1, device=self.device, dtype=torch.float64),
                e2=torch.as_tensor(pv.e2, device=self.device, dtype=torch.float64),
                weight=torch.as_tensor(pv.weight, device=self.device, dtype=torch.float64),
                v_los=torch.as_tensor(pv.v_los_kms, device=self.device, dtype=torch.float64),
                visible=torch.as_tensor(pv.visible, device=self.device),
            ))

        self.me = CuSPME(self.wave_nm, self.line.lande_g, self.line.lambda0_nm,
                         self.wing_nm, cusp_src=cusp_src,
                         device=str(self.device), dtype=getattr(torch, self.fc.dtype))

    # ------------------------------------------------------------------ #
    def alpha_from_params(self, params):
        import torch
        arr = np.asarray(params.detach().cpu().numpy() if hasattr(params, "detach") else params,
                         dtype=np.float64).ravel()
        return torch.as_tensor(params_to_alpha(arr, self.fc.lmax), device=self.device)

    def random_alpha(self, seed: int = 0, amplitude_G: float = 50.0):
        rng = np.random.default_rng(seed)
        p = rng.normal(size=self.n_dof)
        p /= np.sqrt(np.mean(p ** 2)) / amplitude_G
        return self.alpha_from_params(p)

    # ------------------------------------------------------------------ #
    def field(self, alpha):
        """Br, Btheta, Bphi (numpy, G) for coefficients ``alpha`` (complex, nlm)."""
        import torch
        if not isinstance(alpha, torch.Tensor):
            alpha = torch.as_tensor(np.asarray(alpha, dtype=np.complex128), device=self.device)
        Br = torch.real((alpha[:, None] * self.basis["Y"]).sum(0))
        Bt = -torch.real((alpha[:, None] * self.basis["Z"]).sum(0))
        Bp = -torch.real((alpha[:, None] * self.basis["X"]).sum(0))
        return Br, Bt, Bp

    def field_vectors_torch(self, alpha):
        import torch
        Br, Bt, Bp = self.field(alpha)
        st = torch.as_tensor(np.sin(self.grid.clat), device=self.device, dtype=torch.float64)
        ct = torch.as_tensor(np.cos(self.grid.clat), device=self.device, dtype=torch.float64)
        sp = torch.as_tensor(np.sin(self.grid.lon), device=self.device, dtype=torch.float64)
        cp = torch.as_tensor(np.cos(self.grid.lon), device=self.device, dtype=torch.float64)
        return torch.stack([
            Br * st * cp + Bt * ct * cp - Bp * sp,
            Br * st * sp + Bt * ct * sp + Bp * cp,
            Br * ct - Bt * st,
        ])

    # ------------------------------------------------------------------ #
    def synthesize(self, alpha, phases=None, chunk: int | None = None) -> dict:
        """Disk-integrated Stokes IQUV for every phase.

        Parameters
        ----------
        alpha : complex coefficients (nlm,) or real parameters (n_dof,)
        phases : optional subset of phase values (must match ``fc.phases``)

        Returns
        -------
        dict with ``wave_nm``, ``vel_kms``, ``spectra`` (P, 4, L), ``phases``,
        ``weights`` (P, N), ``br/bt/bp/bmag`` (N,) and ``theta_b/phi_b`` (P, N).
        """
        import torch

        if np.asarray(alpha).dtype != np.complex128 and np.asarray(alpha).shape != (self.nlm,):
            alpha_t = self.alpha_from_params(alpha)
        else:
            at = torch.as_tensor(np.asarray(alpha, dtype=np.complex128), device=self.device)
            alpha_t = at if at.numel() == self.nlm else self.alpha_from_params(alpha)

        Bvec = self.field_vectors_torch(alpha_t)
        Br, Bt, Bp = self.field(alpha_t)
        dtype = getattr(torch, self.fc.dtype)

        spectra, weights, thetas, phis, bmags = [], [], [], [], []
        n = self.grid.n
        for pv in self.views:
            if phases is not None and not any(abs(pv["phase"] - p) < 1e-12 for p in phases):
                continue
            Bmag, theta, phi = field_to_me_torch(Bvec, pv["view"], pv["e1"], pv["e2"])
            w = pv["weight"]
            wsum = w.sum()

            out = torch.zeros((4, self.me.n_lambda), dtype=torch.float64, device=self.device)
            step = chunk or self.fc.batch_size
            for i0 in range(0, n, step):
                i1 = min(i0 + step, n)
                sl = slice(i0, i1)
                zeros = torch.zeros(i1 - i0, 1, dtype=dtype, device=self.device)
                s = self.me(
                    zeros + float(self.Dlambda_D_nm),
                    (pv["v_los"][sl] * 1e3).to(dtype).unsqueeze(1),
                    zeros + float(self.atm.eta0),
                    zeros + float(self.atm.S10),
                    zeros + float(self.atm.a_damp),
                    Bmag[sl].to(dtype).unsqueeze(1),
                    theta[sl].to(dtype).unsqueeze(1),
                    phi[sl].to(dtype).unsqueeze(1),
                )                                    # (4, n_i, L) float32
                w_i = w[sl].to(torch.float64)
                out = out + (s.to(torch.float64) * w_i[None, :, None]).sum(1)
            spectra.append(out / wsum)
            weights.append(w)
            thetas.append(theta)
            phis.append(phi)
            bmags.append(Bmag)

        spectra = torch.stack(spectra)               # (P, 4, L)
        return dict(
            wave_nm=self.wave_nm, vel_kms=self.vel_kms,
            phases=np.array([v["phase"] for v in self.views]),
            spectra=spectra.detach().cpu().numpy(),
            weights=torch.stack(weights).detach().cpu().numpy(),
            br=Br.detach().cpu().numpy(), bt=Bt.detach().cpu().numpy(),
            bp=Bp.detach().cpu().numpy(),
            bmag=torch.stack(bmags).detach().cpu().numpy(),
            theta_b=torch.stack(thetas).detach().cpu().numpy(),
            phi_b=torch.stack(phis).detach().cpu().numpy(),
            clat=self.grid.clat, lon=self.grid.lon, area=self.grid.area,
        )
