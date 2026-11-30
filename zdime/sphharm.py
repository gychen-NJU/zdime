# -*- coding: utf-8 -*-
"""Spherical-harmonic potential field, following ZDIpy ``magneticGeom.py``.

Conventions (ZDIpy commit 86d9f98c, potential mode beta=alpha, gamma=0)::

    Y_lm = c_lm P_lm(cos t) exp(i m p)
    Z_lm = c_lm/(l+1) dP_lm/dt exp(i m p)
    X_lm = i c_lm m/(l+1) P_lm/sin(t) exp(i m p)

    Br =  Re sum alpha_lm Y_lm
    Bt = -Re sum alpha_lm Z_lm      (theta = colatitude direction)
    Bp = -Re sum alpha_lm X_lm

This is exactly -grad(Phi) with Phi = sum alpha_lm/(l+1) r^-(l+1) Y_lm at r=1,
so the field is both divergence- and curl-free (verified in tests).

Parameterisation: Br is real, so Im(alpha_l0) never contributes.  The free
real parameters are Re(alpha_lm) for all m and Im(alpha_lm) for m >= 1, i.e.
L(L+2) numbers for lmax=L.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import factorial


@dataclass
class HarmonicBasis:
    """Pre-computed complex basis terms on a set of surface points."""

    lmax: int
    l: np.ndarray        # (nlm,)
    m: np.ndarray        # (nlm,)
    Y: np.ndarray        # (nlm, N) complex128
    Z: np.ndarray        # (nlm, N) complex128
    X: np.ndarray        # (nlm, N) complex128

    @property
    def nlm(self) -> int:
        return int(self.l.size)

    @property
    def n_dof(self) -> int:
        return int(self.lmax * (self.lmax + 2))


def lm_table(lmax: int) -> tuple[np.ndarray, np.ndarray]:
    """(l, m) pairs ordered l = 1..lmax, inside each l m = 0..l (ZDIpy order)."""
    ls, ms = [], []
    for l in range(1, int(lmax) + 1):
        for m in range(0, l + 1):
            ls.append(l)
            ms.append(m)
    return np.asarray(ls, dtype=int), np.asarray(ms, dtype=int)


def build_basis(lmax: int, clat: np.ndarray, lon: np.ndarray) -> HarmonicBasis:
    """Evaluate Y, Z, X on points with colatitude ``clat`` and longitude ``lon``.

    P_l^m comes from ``scipy.special.lpmv`` (Condon-Shortley phase included, as
    in ZDIpy); dP/dtheta follows from the standard recurrence
    ``(1-x^2) dP_l^m/dx = (l+m) P_{l-1}^m - l x P_l^m`` with ``x = cos theta``.
    """
    from scipy.special import lpmv

    clat = np.asarray(clat, dtype=np.float64).ravel()
    lon = np.asarray(lon, dtype=np.float64).ravel()
    if clat.shape != lon.shape:
        raise ValueError("clat and lon must have the same shape")
    lmax = int(lmax)
    l, m = lm_table(lmax)
    nlm, npts = l.size, clat.size

    Y = np.zeros((nlm, npts), dtype=np.complex128)
    Z = np.zeros((nlm, npts), dtype=np.complex128)
    X = np.zeros((nlm, npts), dtype=np.complex128)

    c_lm = np.sqrt((2 * l + 1) / (4 * np.pi) *
                   factorial(l - m) / factorial(l + m))

    # group points by colatitude value to reuse the Legendre evaluations
    uniq: dict[float, list[int]] = {}
    for i, t in enumerate(clat):
        uniq.setdefault(float(t), []).append(i)

    for th, idx in uniq.items():
        x = math.cos(th)
        sin_th = math.sin(th)
        idx = np.asarray(idx, dtype=int)
        ph = lon[idx]
        eim = np.exp(1j * np.outer(m, ph))          # (nlm, len(idx))

        Pvals = np.empty(nlm)
        dPdth = np.empty(nlm)
        for k in range(nlm):
            li, mi = int(l[k]), int(m[k])
            P = lpmv(mi, li, x)
            Pprev = lpmv(mi, li - 1, x) if li - 1 >= mi else 0.0
            dPdx = ((li + mi) * Pprev - li * x * P) / (1.0 - x * x) if abs(1.0 - x * x) > 1e-15 else 0.0
            Pvals[k] = P
            dPdth[k] = -sin_th * dPdx               # dP/dtheta = -sin(theta) dP/dx

        Y[:, idx] = (c_lm[:, None] * Pvals[:, None]) * eim
        Z[:, idx] = (c_lm[:, None] / (l + 1)[:, None] * dPdth[:, None]) * eim
        with np.errstate(invalid="ignore", divide="ignore"):
            X[:, idx] = (1j * c_lm[:, None] * m[:, None] / (l + 1)[:, None]
                         * Pvals[:, None] / sin_th) * eim
        X[:, idx] = np.nan_to_num(X[:, idx], nan=0.0, posinf=0.0, neginf=0.0)

    return HarmonicBasis(lmax=lmax, l=l, m=m, Y=Y, Z=Z, X=X)


def field_from_alpha(alpha: np.ndarray, basis: HarmonicBasis) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Br, Btheta, Bphi from complex coefficients ``alpha`` (nlm,)."""
    alpha = np.asarray(alpha, dtype=np.complex128).ravel()
    if alpha.size != basis.nlm:
        raise ValueError(f"alpha has {alpha.size} coefficients, basis has {basis.nlm}")
    c = alpha[:, None]
    Br = np.real(np.sum(c * basis.Y, axis=0))
    Bt = -np.real(np.sum(c * basis.Z, axis=0))
    Bp = -np.real(np.sum(c * basis.X, axis=0))
    return Br, Bt, Bp


def field_vectors(Br: np.ndarray, Bt: np.ndarray, Bp: np.ndarray,
                  clat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Cartesian components (3, N) of B in the stellar frame."""
    st, ct = np.sin(clat), np.cos(clat)
    sp, cp = np.sin(lon), np.cos(lon)
    Bx = Br * st * cp + Bt * ct * cp - Bp * sp
    By = Br * st * sp + Bt * ct * sp + Bp * cp
    Bz = Br * ct - Bt * st
    return np.vstack([Bx, By, Bz])


# --------------------------------------------------------------------------- #
# real parameter vector <-> complex coefficients
# --------------------------------------------------------------------------- #
def param_names(lmax: int) -> list[str]:
    names = []
    for l, m in zip(*lm_table(lmax)):
        names.append(f"a{l}_{m}_re")
        if m > 0:
            names.append(f"a{l}_{m}_im")
    return names


def params_to_alpha(params: np.ndarray, lmax: int) -> np.ndarray:
    """Pack the real parameter vector into complex alpha (Im for m=0 = 0)."""
    l, m = lm_table(lmax)
    params = np.asarray(params, dtype=np.float64).ravel()
    if params.size != lmax * (lmax + 2):
        raise ValueError(f"expected {lmax*(lmax+2)} params for lmax={lmax}, got {params.size}")
    alpha = np.zeros(l.size, dtype=np.complex128)
    k = 0
    for i, mi in enumerate(m):
        alpha[i] = params[k] + 0j
        k += 1
        if mi > 0:
            alpha[i] += 1j * params[k]
            k += 1
    return alpha


def alpha_to_params(alpha: np.ndarray, lmax: int) -> np.ndarray:
    l, m = lm_table(lmax)
    alpha = np.asarray(alpha, dtype=np.complex128).ravel()
    out = []
    for mi, ai in zip(m, alpha):
        out.append(ai.real)
        if mi > 0:
            out.append(ai.imag)
    return np.asarray(out, dtype=np.float64)


# --------------------------------------------------------------------------- #
# fitting a radial-field map
# --------------------------------------------------------------------------- #
def design_matrix(basis: HarmonicBasis) -> np.ndarray:
    """Real design matrix A with Br = A @ params."""
    cols = []
    for i, mi in enumerate(basis.m):
        cols.append(np.real(basis.Y[i]))
        if mi > 0:
            cols.append(-np.imag(basis.Y[i]))
    return np.asarray(cols).T     # (N, ndof)


def fit_br(br: np.ndarray, basis: HarmonicBasis, mask: np.ndarray | None = None,
           rcond: float | None = None) -> tuple[np.ndarray, dict]:
    """Least-squares fit of alpha to a radial-field map (Gauss units)."""
    br = np.asarray(br, dtype=np.float64).ravel()
    A = design_matrix(basis)
    if mask is None:
        mask = np.isfinite(br)
    mask = np.asarray(mask, dtype=bool)
    sol, *_ = np.linalg.lstsq(A[mask], br[mask], rcond=rcond)
    resid = A @ sol - br
    stats = {
        "n_points": int(mask.sum()),
        "n_dof": int(A.shape[1]),
        "rms_residual_G": float(np.sqrt(np.nanmean(resid[mask] ** 2))),
        "rms_data_G": float(np.sqrt(np.nanmean(br[mask] ** 2))),
    }
    return sol, stats


def power_spectrum(alpha: np.ndarray, lmax: int) -> np.ndarray:
    """Sum over m of |alpha_lm|^2, per degree l (index 0 unused)."""
    l, _ = lm_table(lmax)
    out = np.zeros(lmax + 1)
    for li, ai in zip(l, alpha):
        out[li] += abs(ai) ** 2
    return out
