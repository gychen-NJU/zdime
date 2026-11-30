# -*- coding: utf-8 -*-
"""Plotting helpers (English labels, 300 dpi; every figure gets a .md sidecar)."""

from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _sym(v, q=99.5):
    a = np.abs(np.asarray(v, dtype=np.float64))
    a = a[np.isfinite(a)]
    return float(np.percentile(a, q)) if a.size else 1.0


def plot_map(lon_deg, lat_deg, data, out_png, title="", cbar_label="B [G]",
             vmax=None, cmap="RdBu_r", dpi=300):
    """Lat-lon (Carrington) map of a scalar field."""
    lim = vmax if vmax is not None else _sym(data)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    im = ax.pcolormesh(lon_deg, lat_deg, data, cmap=cmap, vmin=-lim, vmax=lim,
                       shading="auto", rasterized=True)
    ax.set_xlabel("Longitude [deg]")
    ax.set_ylabel("Latitude [deg]")
    ax.set_title(title)
    ax.set_xlim(0, 360); ax.set_ylim(-90, 90)
    cb = fig.colorbar(im, ax=ax, pad=0.01)
    cb.set_label(cbar_label)
    fig.tight_layout()
    fig.savefig(out_png, dpi=dpi)
    plt.close(fig)


def plot_dynamic_spectrum(phases, vel_kms, spectra, out_png, stokes_index=3,
                          title="", cbar_label="", cmap="RdBu_r", dpi=300):
    """Phase-vs-velocity image of one Stokes parameter."""
    s = np.asarray(spectra)[:, stokes_index, :]
    lim = _sym(s)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    # rows = phases, columns = velocity
    im = ax.imshow(s, aspect="auto", origin="lower", cmap=cmap,
                   extent=[vel_kms[0], vel_kms[-1], phases[0], phases[-1]],
                   vmin=-lim, vmax=lim, interpolation="nearest")
    ax.set_xlabel("Velocity [km/s]")
    ax.set_ylabel("Rotation phase")
    ax.set_title(title)
    cb = fig.colorbar(im, ax=ax, pad=0.01)
    cb.set_label(cbar_label)
    fig.tight_layout()
    fig.savefig(out_png, dpi=dpi)
    plt.close(fig)


def plot_phase_profiles(phases, vel_kms, spectra, out_png, stokes_index=3,
                        selected=None, title="", ylabel="", dpi=300):
    """Overlay of Stokes profiles at selected phases."""
    sp = np.asarray(spectra)
    if selected is None:
        selected = np.linspace(0, len(phases) - 1, 6).round().astype(int)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for k in selected:
        ax.plot(vel_kms, sp[k, stokes_index, :], lw=1.2,
                label=f"phase {phases[k]:.3f}")
    ax.set_xlabel("Velocity [km/s]")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=dpi)
    plt.close(fig)


def plot_power(l_deg, power, out_png, title="", dpi=300):
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.plot(l_deg, power, "o-", ms=3)
    ax.set_xlabel("Degree l")
    ax.set_ylabel(r"$\sum_m |\alpha_{lm}|^2$  [G$^2$]")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=dpi)
    plt.close(fig)
