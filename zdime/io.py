# -*- coding: utf-8 -*-
"""I/O helpers: HMI synoptic maps and sampling onto the stellar grid."""

from __future__ import annotations

import numpy as np


def read_hmi_synoptic(path: str) -> dict:
    """Read an HMI CEA synoptic map (HDU 1, ``CRLT-CEA`` / ``CRLN-CEA``).

    Returns
    -------
    dict with ``sinlat`` (1D, ascending), ``lat`` (1D, rad), ``lon`` (1D, rad,
    increasing with column index 0..2pi after unwrapping), ``br`` (ny, nx) in G.
    """
    from astropy.io import fits

    with fits.open(path) as hdul:
        hdu = None
        for h in hdul:
            if h.data is not None and h.data.ndim == 2:
                hdu = h
                break
        if hdu is None:
            raise RuntimeError(f"no 2-D image found in {path}")
        data = np.array(hdu.data, dtype=np.float64)
        hdr = hdu.header

    ny, nx = data.shape
    sinlat = (np.arange(1, ny + 1) - hdr["CRPIX2"]) * hdr["CDELT2"] + hdr["CRVAL2"]
    lat = np.arcsin(np.clip(sinlat, -1.0, 1.0))

    lon_deg = ((np.arange(1, nx + 1) - hdr["CRPIX1"]) * hdr["CDELT1"] + hdr["CRVAL1"]) % 360.0
    # make the longitude axis monotonically increasing 0..360
    order = np.argsort(lon_deg)
    lon_deg = lon_deg[order]
    data = data[:, order]
    if lon_deg[0] > 0:                      # ensure the axis starts at 0
        lon_deg = lon_deg - lon_deg[0]
    lon = np.radians(lon_deg)

    return dict(br=data, sinlat=sinlat, lat=lat, lon=lon,
                bunit=hdr.get("BUNIT", "G"), header=dict(hdr), shape=(ny, nx))


def sample_synoptic(smap: dict, clat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Nearest-neighbour sampling of a synoptic map at (clat, lon) grid points."""
    lat = np.pi / 2.0 - np.asarray(clat, dtype=np.float64)
    sinlat = np.sin(lat)
    lon = np.mod(np.asarray(lon, dtype=np.float64), 2 * np.pi)

    rows = np.abs(smap["sinlat"][:, None] - sinlat[None, :]).argmin(axis=0)
    # longitude axis is sorted and starts at 0 (radians)
    lon_axis = np.mod(smap["lon"], 2 * np.pi)
    cols = np.abs(lon_axis[:, None] - lon[None, :]).argmin(axis=0)
    return smap["br"][rows, cols]


def save_result(path: str, **arrays) -> None:
    """Save a dict of arrays to an ``.npz`` file (float64 where possible)."""
    np.savez_compressed(path, **arrays)
