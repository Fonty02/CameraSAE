"""Geometry of ordered camera pairs in the 518 x 518 VGGT image plane."""

import torch
from torch import Tensor

# Sample the interior of A. Each homogeneous point maps to a line in B.
_GRID = torch.tensor([[x, y, 1] for x in (103, 259, 415) for y in (103, 259, 415)], dtype=torch.float64)


def epipolar(rotation: Tensor, translation: Tensor, intrinsic: Tensor) -> dict[str, Tensor]:
    """Compute F, mean line orientation modulo 180 degrees and circular dispersion."""
    x, y, z = translation.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(-1, 3, 3)
    inv = torch.linalg.inv(intrinsic)
    fundamental = inv[1:].mT @ skew @ rotation @ inv[0]

    # A line (a,b,c) has tangent (b,-a). Squaring its complex direction
    # identifies opposite tangents before taking the circular mean.
    a, b, _ = (fundamental @ _GRID.T).unbind(1)
    tangent = torch.complex(b, -a)
    doubled = (tangent / tangent.abs()).square()
    valid = doubled.isfinite()
    mean = doubled.masked_fill(~valid, 0).sum(1) / valid.sum(1)
    angle = (mean.angle().rad2deg() / 2) % 180
    return {"F": fundamental, "epipolar_deg": angle.masked_fill(mean.abs() < 1e-8, torch.nan),
            "dispersion": 1 - mean.abs().clamp_max(1)}


def geometry(extrinsic: Tensor, intrinsic: Tensor) -> dict[str, Tensor]:
    """Express B relative to A, including when VGGT predicts a non-identity A."""
    r, t = extrinsic.double().split([3, 1], dim=-1)
    rotation = r[1:] @ r[0].T
    translation = (t[1:] - rotation @ t[0]).squeeze(-1)
    # The position of B in A is the camera center, not the extrinsic translation.
    center = -(rotation.mT @ translation.unsqueeze(-1)).squeeze(-1)
    distance = center.norm(dim=1)
    degenerate = distance <= 1e-8
    positive = distance[~degenerate]
    median = positive.quantile(0.5) if len(positive) else torch.nan
    intrinsic = intrinsic.double()
    focal = intrinsic.diagonal(dim1=-2, dim2=-1)[:, :2]
    fov = 2 * (259 / focal).atan().rad2deg()
    trace = rotation.diagonal(dim1=-2, dim2=-1).sum(-1)
    values = {
        "rotation": rotation, "rotation_deg": ((trace - 1) / 2).clamp(-1, 1).acos().rad2deg(),
        "direction": center / distance.masked_fill(degenerate, torch.nan)[:, None],
        "baseline": distance / median,
        "focal": focal[1:], "fov_deg": fov[1:], "delta_fov_deg": fov[1:] - fov[0],
        **epipolar(rotation, translation.masked_fill(degenerate[:, None], torch.nan), intrinsic),
    }
    return {key: value.float() for key, value in values.items()}
