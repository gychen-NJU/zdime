# -*- coding: utf-8 -*-
"""Differentiable ZDI objective and AdamW inversion (test harness)."""
from __future__ import annotations
import numpy as np, torch
from .fieldframe import field_to_me_torch


class Inverter:
    def __init__(self, model, mode="IQUV", lam=1e-5):
        self.m = model; self.mode = mode; self.lam = lam
        l, m = torch.as_tensor(model.l), torch.as_tensor(model.m)
        self.nre = int(l.numel()); self.nim = int((m > 0).sum())
        self.n_dof = model.n_dof
        self.im_idx = torch.nonzero(m > 0, as_tuple=False).ravel().to(model.device)
        self.dev = model.device

    def alpha(self, q):
        """q: (n_dof,) nn.Parameter -> complex alpha (nlm,)."""
        re = q[: self.nre] * 10.0
        im = torch.zeros(self.nre, dtype=q.dtype, device=q.device)
        im = im.index_put((self.im_idx,), q[self.nre:] * 10.0)
        return torch.complex(re, im)

    def spectra(self, alpha, dld, eta0, S10, adamp):
        m = self.m; Bvec = m.field_vectors_torch(alpha)
        outs = []
        for pv in m.views:
            Bmag, th, ph = field_to_me_torch(Bvec, pv["view"], pv["e1"], pv["e2"])
            n = Bmag.numel(); f32 = torch.float32
            col = lambda v: (v * torch.ones(n, 1, dtype=f32, device=m.device))
            w = pv["weight"].to(torch.float64)
            s = m.me(col(dld), (pv["v_los"] * 1e3).to(f32).unsqueeze(1),
                     col(eta0), col(S10), col(adamp),
                     Bmag.to(f32).unsqueeze(1), th.to(f32).unsqueeze(1), ph.to(f32).unsqueeze(1))
            outs.append((s.to(torch.float64) * w[None, :, None]).sum(1) / w.sum())
        return torch.stack(outs)                      # (P,4,L)

    def loss(self, q, atm, data, sig, sel):
        a = self.alpha(q)
        s = self.spectra(a, atm["dld"], atm["eta0"], atm["S10"], atm["adamp"])
        chi2 = (((s[:, sel] - data[:, sel]) / sig[:, sel]) ** 2).mean()
        reg = self.lam * (q ** 2).mean()
        prior = ((torch.log(atm["dld"] / 3.4716e-3)) ** 2
                 + (torch.log(atm["eta0"] / 10.0)) ** 2
                 + (torch.log(atm["S10"] / 1.0)) ** 2)
        return chi2 + reg + 1e-3 * prior, chi2.detach(), s
