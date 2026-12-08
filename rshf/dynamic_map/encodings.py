"""Location and time encodings for Dynamic Map (Salem, Workman, Jacobs, CVPR 2020).

Adapted from mvrl/dynamic_map2 (dm2/encodings.py, commit 8feb334), Apache-2.0 License.

``ecef`` and ``time_original`` follow CVPR 2020 Sec. 4.3: WGS84 ECEF coordinates
divided by the semi-major axis, and month/hour linearly scaled to ``[-1, 1]``.
``time_cyclic`` and ``time_solar`` are modernized encodings for cyclic clock time
and NOAA solar position (elevation, azimuth, and day-of-year).
"""

from __future__ import annotations

import math

import torch

WGS84_A = 6378137.0
WGS84_E2 = 6.69437999014e-3

TIME_DIMS = {"original": 2, "cyclic": 4, "solar": 5}


def ecef(lat: torch.Tensor, lon: torch.Tensor) -> torch.Tensor:
    """Convert ``(N,)`` degrees to ``(N, 3)`` WGS84 ECEF divided by the semi-major axis."""
    phi, lam = torch.deg2rad(lat), torch.deg2rad(lon)
    n = 1.0 / torch.sqrt(1 - WGS84_E2 * torch.sin(phi) ** 2)
    x = n * torch.cos(phi) * torch.cos(lam)
    y = n * torch.cos(phi) * torch.sin(lam)
    z = n * (1 - WGS84_E2) * torch.sin(phi)
    return torch.stack([x, y, z], -1)


def time_original(month: torch.Tensor, hour: torch.Tensor) -> torch.Tensor:
    """Map ``month`` in ``1..12`` and ``hour`` in ``0..23`` to ``(N, 2)`` in ``[-1, 1]``."""
    return torch.stack([(month - 1) / 11 * 2 - 1, hour / 23 * 2 - 1], -1)


def time_cyclic(month: torch.Tensor, hour: torch.Tensor) -> torch.Tensor:
    """Map ``month`` in ``1..12`` and ``hour`` in ``0..23`` to ``(N, 4)`` sin/cos features."""
    m = 2 * math.pi * (month - 1) / 12
    h = 2 * math.pi * hour / 24
    return torch.stack([m.sin(), m.cos(), h.sin(), h.cos()], -1)


def solar_position(
    lat: torch.Tensor,
    lon: torch.Tensor,
    doy: torch.Tensor,
    hour_utc: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Approximate solar elevation and azimuth in radians (NOAA low-accuracy formulas).

    ``doy`` is day-of-year (``1..366``, float ok) and ``hour_utc`` is UTC hour.
    """
    g = 2 * math.pi / 365 * (doy - 1 + (hour_utc - 12) / 24)
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * torch.cos(g)
        - 0.032077 * torch.sin(g)
        - 0.014615 * torch.cos(2 * g)
        - 0.040849 * torch.sin(2 * g)
    )
    decl = (
        0.006918
        - 0.399912 * torch.cos(g)
        + 0.070257 * torch.sin(g)
        - 0.006758 * torch.cos(2 * g)
        + 0.000907 * torch.sin(2 * g)
        - 0.002697 * torch.cos(3 * g)
        + 0.00148 * torch.sin(3 * g)
    )
    tst = hour_utc * 60 + eqtime + 4 * lon  # true solar time in minutes
    ha = torch.deg2rad(tst / 4 - 180)
    phi = torch.deg2rad(lat)
    cos_zen = (
        torch.sin(phi) * torch.sin(decl) + torch.cos(phi) * torch.cos(decl) * torch.cos(ha)
    ).clamp(-1, 1)
    zen = torch.acos(cos_zen)
    elev = math.pi / 2 - zen
    az = (
        torch.atan2(
            torch.sin(ha),
            torch.cos(ha) * torch.sin(phi) - torch.tan(decl) * torch.cos(phi),
        )
        + math.pi
    )
    return elev, az % (2 * math.pi)


def time_solar(
    lat: torch.Tensor,
    lon: torch.Tensor,
    doy: torch.Tensor,
    hour_utc: torch.Tensor,
) -> torch.Tensor:
    """Return ``(N, 5)`` features: ``[sin(elev), sin(az), cos(az), sin(doy), cos(doy)]``."""
    elev, az = solar_position(lat, lon, doy, hour_utc)
    d = 2 * math.pi * (doy - 1) / 365.25
    return torch.stack([elev.sin(), az.sin(), az.cos(), d.sin(), d.cos()], -1)
