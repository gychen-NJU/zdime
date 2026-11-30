# -*- coding: utf-8 -*-
"""Differentiable ZDI objective and solver.

The inversion unknowns are the real spherical-harmonic parameters ``q``
(``alpha = 10 * q``) and four global ME atmosphere parameters
(``dld`` [nm], ``eta0``, ``S10``, ``adamp``).

Typical use::

    inv = Inverter(model, lmax=10, lam=1e-5)
    q, atm = inv.init_params(init="random", seed=0, scale=1.0)
    res = inv.solve(data, sig, sel=(3,), iters=300, optimizer="adamw")
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch

from .fieldframe import field_to_me_torch
from .sphharm import alpha_to_params, params_to_alpha

ATM_DEFAULT = dict(dld=3.4716e-3, eta0=10.0, S10=1.0, adamp=0.5)
ATM_POSITIVE = ("dld", "eta0", "S10")     # optimised in log space when atm_mode="log"


class Inverter:
    """Objective + solver for the ME-ZDI forward model."""

    def __init__(self, model, lmax: int | None = None, lam: float = 1e-5,
                 prior_weight: float = 1e-3, atm_mode: str = "log",
                 atm_ref: dict | None = None):
        self.m = model
        self.lam = float(lam)
        self.prior_weight = float(prior_weight)
        self.atm_mode = atm_mode
        self.atm_ref = dict(ATM_DEFAULT if atm_ref is None else atm_ref)
        self.lmax = int(model.fc.lmax if lmax is None else lmax)
        if self.lmax != int(model.fc.lmax):
            raise ValueError(f"lmax={self.lmax} does not match model.fc.lmax={model.fc.lmax}")
        self.n_dof = int(model.n_dof)
        m = torch.as_tensor(model.m)
        self.nre = int(torch.as_tensor(model.l).numel())
        self.im_idx = torch.nonzero(m > 0, as_tuple=False).ravel().to(model.device)
        self.dev = model.device

    # ------------------------------------------------------------------ #
    # parameters
    # ------------------------------------------------------------------ #
    def alpha(self, q):
        """Real parameter vector -> complex alpha (nlm,)."""
        re = q[: self.nre] * 10.0
        im = torch.zeros(self.nre, dtype=q.dtype, device=q.device)
        im = im.index_put((self.im_idx,), q[self.nre:] * 10.0)
        return torch.complex(re, im)

    def q_from_alpha(self, alpha) -> torch.Tensor:
        """Rows of ``alpha_to_params`` divided by 10 (inverse of ``alpha``)."""
        a = np.asarray(alpha, dtype=np.complex128)
        p = alpha_to_params(a, self.lmax)
        return torch.as_tensor(p / 10.0, dtype=torch.float64, device=self.dev).clone()

    def init_atm(self, atmosphere: dict | None = None) -> dict:
        """Create leaf tensors for the atmosphere parameters."""
        atm = dict(ATM_DEFAULT if atmosphere is None else atmosphere)
        out = {}
        for k, v in atm.items():
            out[k] = torch.tensor(float(v), dtype=torch.float64, device=self.dev,
                                  requires_grad=True)
        return out

    def init_params(self, init: str = "random", seed: int = 0, scale: float = 1.0,
                    alpha=None, atmosphere: dict | None = None):
        """Allocate ``q`` and the atmosphere parameters.

        Parameters
        ----------
        init : "zeros" | "random" | "alpha"
        seed : RNG seed for ``init="random"``
        scale : standard deviation of ``q`` for random init (``alpha ~ 10*scale`` G)
        alpha : complex coefficients to start from (``init="alpha"`` or explicit)
        atmosphere : dict with any of ``dld/eta0/S10/adamp``
        """
        if alpha is not None:
            q0 = self.q_from_alpha(alpha)
        elif init == "zeros":
            q0 = torch.zeros(self.n_dof, dtype=torch.float64, device=self.dev)
        elif init == "random":
            g = torch.Generator(device=self.dev).manual_seed(int(seed))
            q0 = torch.randn(self.n_dof, generator=g, device=self.dev, dtype=torch.float64) * scale
        else:
            raise ValueError(f"unknown init={init!r}")
        q = q0.clone().requires_grad_(True)
        return q, self.init_atm(atmosphere)

    # ------------------------------------------------------------------ #
    # forward / objective
    # ------------------------------------------------------------------ #
    def spectra(self, alpha, dld, eta0, S10, adamp):
        m = self.m
        Bvec = m.field_vectors_torch(alpha)
        outs = []
        for pv in m.views:
            Bmag, th, ph = field_to_me_torch(Bvec, pv["view"], pv["e1"], pv["e2"])
            n = Bmag.numel()
            f32 = torch.float32
            col = lambda v: (v * torch.ones(n, 1, dtype=f32, device=m.device))
            w = pv["weight"].to(torch.float64)
            s = m.me(col(dld), (pv["v_los"] * 1e3).to(f32).unsqueeze(1),
                     col(eta0), col(S10), col(adamp),
                     Bmag.to(f32).unsqueeze(1), th.to(f32).unsqueeze(1), ph.to(f32).unsqueeze(1))
            outs.append((s.to(torch.float64) * w[None, :, None]).sum(1) / w.sum())
        return torch.stack(outs)                      # (P, 4, L)

    def _atm_physical(self, raw: dict) -> dict:
        """Map optimiser leaves to physical atmosphere parameters."""
        if self.atm_mode != "log":
            return raw
        out = dict(raw)
        for k in ATM_POSITIVE:
            out[k] = torch.exp(raw[k])
        return out

    def loss(self, q, atm, data, sig, sel=(3,)):
        """Regularised chi2.  ``atm`` may be raw (log mode) or physical."""
        atm_phys = self._atm_physical(atm)
        a = self.alpha(q)
        s = self.spectra(a, **atm_phys)
        sel = list(sel)
        chi2 = (((s[:, sel] - data[:, sel]) / sig[:, sel]) ** 2).mean()
        reg = self.lam * (q ** 2).mean()
        ref = self.atm_ref
        prior = sum((torch.log(atm_phys[k] / float(ref[k])) ** 2) for k in ATM_POSITIVE)
        return chi2 + reg + self.prior_weight * prior, chi2, s

    # ------------------------------------------------------------------ #
    # solver
    # ------------------------------------------------------------------ #
    def solve(self, data, sig, sel=(3,), optimizer: str = "adamw", iters: int = 300,
              lr: float = 2e-2, lr_atm: float = 2e-3, weight_decay: float = 0.0,
              scheduler: str | None = "cosine", eta_min: float = 2e-3,
              lbfgs_steps: int = 0, lbfgs_inner: int = 10, lbfgs_lr: float = 0.5,
              init: str = "random", seed: int = 0, scale: float = 1.0,
              alpha=None, atmosphere: dict | None = None,
              callback=None):
        """Run the inversion.

        Returns a dict with ``q``, ``atm`` (physical + raw), ``alpha``,
        ``spectra``, ``hist`` (total loss), ``chi2`` (final chi2).
        """
        q, atm = self.init_params(init=init, seed=seed, scale=scale,
                                  alpha=alpha, atmosphere=atmosphere)
        if self.atm_mode == "log":                     # optimise log of positive params
            for k in ATM_POSITIVE:
                atm[k] = torch.log(atm[k].detach()).clone().requires_grad_(True)
        params = [q] + list(atm.values())
        hist = []
        if optimizer == "adamw":
            opt = torch.optim.AdamW([{"params": [q], "lr": lr},
                                     {"params": [atm[k] for k in atm], "lr": lr_atm}],
                                    weight_decay=weight_decay)
            sched = None
            if scheduler == "cosine":
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                    opt, T_max=max(iters, 1), eta_min=eta_min)
            for it in range(iters):
                opt.zero_grad()
                L, chi2, _ = self.loss(q, atm, data, sig, sel)
                L.backward(); opt.step()
                if sched is not None:
                    sched.step()
                hist.append(float(L.detach()))
                if callback is not None:
                    callback(it, L.detach(), chi2.detach())
        elif optimizer == "lbfgs":
            opt = torch.optim.LBFGS(params, lr=lbfgs_lr,
                                    max_iter=max(1, lbfgs_steps),
                                    history_size=20,
                                    line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                L, _, _ = self.loss(q, atm, data, sig, sel)
                L.backward()
                return L

            L = opt.step(closure)
            hist.append(float(L.detach()))
        else:
            raise ValueError(f"unknown optimizer={optimizer!r}")

        with torch.no_grad():
            atm_phys = self._atm_physical(atm)
            a = self.alpha(q)
            s = self.spectra(a, **atm_phys)
            _, chi2, _ = self.loss(q, atm, data, sig, sel)
        return dict(q=q.detach(), atm={k: float(v) for k, v in atm_phys.items()},
                    atm_raw={k: v.detach() for k, v in atm.items()},
                    alpha=a.detach(), spectra=s.detach(),
                    hist=np.asarray(hist), chi2=float(chi2.detach()))
