"""Quaternion and spatial-vector helpers, batched over leading dims.

Quaternions are (w, x, y, z), as in MuJoCo. Spatial vectors are Plücker coordinates
taken at the world origin: a motion is [ω; v] with v the velocity of the body-fixed
point that is momentarily at the origin, a force is [n; f] with n the moment about
the origin. All frames are world-aligned.
"""

from __future__ import annotations

import torch
from torch import Tensor


def cross(a: Tensor, b: Tensor) -> Tensor:
  """Cross product over the last dim, broadcasting leading dims."""
  a, b = torch.broadcast_tensors(a, b)
  return torch.linalg.cross(a, b, dim=-1)


def mm(a: Tensor, b: Tensor) -> Tensor:
  """a @ b for small matrices [..., n, k] @ [..., k, m] as broadcast-multiply-sum.

  cuBLAS batched GEMM is slow for 10⁵ tiny (3×3, 6×6) matrices; this is one fused
  elementwise kernel plus a reduction.
  """
  return (a.unsqueeze(-1) * b.unsqueeze(-3)).sum(-2)


def mv(a: Tensor, x: Tensor) -> Tensor:
  """a @ x for small matrices a [..., n, k] and vectors x [..., k]."""
  return (a * x.unsqueeze(-2)).sum(-1)


def tree_mix(mat: Tensor, x: Tensor) -> Tensor:
  """Σ_j mat[i, j] x[..., j, :] for a static matrix mat [n, m] and x [..., m, k],
  as one large GEMM over (batch × k) columns instead of a batched small one."""
  batch = x.shape[:-2]
  m, k = x.shape[-2:]
  cols = x.movedim(-2, 0).reshape(m, -1)
  return (mat @ cols).reshape(mat.shape[0], *batch, k).movedim(0, -2)


def quat_mul(a: Tensor, b: Tensor) -> Tensor:
  aw, ax, ay, az = a.unbind(-1)
  bw, bx, by, bz = b.unbind(-1)
  return torch.stack(
    [
      aw * bw - ax * bx - ay * by - az * bz,
      aw * bx + ax * bw + ay * bz - az * by,
      aw * by - ax * bz + ay * bw + az * bx,
      aw * bz + ax * by - ay * bx + az * bw,
    ],
    -1,
  )


def quat_rotate(q: Tensor, v: Tensor) -> Tensor:
  """Rotate v by unit quaternion q."""
  w = q[..., :1]
  u = q[..., 1:]
  t = 2.0 * cross(u, v)
  return v + w * t + cross(u, t)


def quat_to_mat(q: Tensor) -> Tensor:
  w, x, y, z = q.unbind(-1)
  return torch.stack(
    [
      1 - 2 * (y * y + z * z),
      2 * (x * y - w * z),
      2 * (x * z + w * y),
      2 * (x * y + w * z),
      1 - 2 * (x * x + z * z),
      2 * (y * z - w * x),
      2 * (x * z - w * y),
      2 * (y * z + w * x),
      1 - 2 * (x * x + y * y),
    ],
    -1,
  ).reshape(*q.shape[:-1], 3, 3)


def quat_normalize(q: Tensor) -> Tensor:
  return q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def axis_angle_quat(axis: Tensor, angle: Tensor) -> Tensor:
  """Quaternion of rotation by `angle` [...] about unit `axis` [..., 3]."""
  half = 0.5 * angle.unsqueeze(-1)
  return torch.cat([torch.cos(half), torch.sin(half) * axis], -1)


def cross_motion(a: Tensor, b: Tensor) -> Tensor:
  """Spatial motion cross product a ×ₘ b of [..., 6] motions."""
  w, v = a[..., :3], a[..., 3:]
  bw, bv = b[..., :3], b[..., 3:]
  return torch.cat(
    [cross(w, bw), cross(w, bv) + cross(v, bw)],
    -1,
  )


def cross_force(a: Tensor, f: Tensor) -> Tensor:
  """Spatial force cross product a ×* f of motion a and force f, [..., 6]."""
  w, v = a[..., :3], a[..., 3:]
  n, fl = f[..., :3], f[..., 3:]
  return torch.cat(
    [cross(w, n) + cross(v, fl), cross(w, fl)],
    -1,
  )


def inertia_apply(mass: Tensor, com: Tensor, inertia: Tensor, m: Tensor) -> Tensor:
  """Momentum I·m of a rigid body for motion m [..., 6].

  mass [...], com [..., 3] (world), inertia [..., 3, 3] about the com (world-aligned).
  Returns [L_origin; p].
  """
  w, v = m[..., :3], m[..., 3:]
  vc = v + cross(w, com)
  p = mass.unsqueeze(-1) * vc
  lin = mv(inertia, w) + cross(com, p)
  return torch.cat([lin, p], -1)


def spatial_inertia(mass: Tensor, com: Tensor, inertia: Tensor) -> Tensor:
  """6×6 spatial inertia at the origin, in the [ω; v] / [n; f] ordering."""
  c = skew(com)
  m = mass[..., None, None]
  eye = torch.eye(3, dtype=com.dtype, device=com.device).expand_as(c)
  top = torch.cat([inertia + m * mm(c, c.transpose(-1, -2)), m * c], -1)
  bot = torch.cat([m * c.transpose(-1, -2), m * eye], -1)
  return torch.cat([top, bot], -2)


def skew(v: Tensor) -> Tensor:
  x, y, z = v.unbind(-1)
  zero = torch.zeros_like(x)
  return torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(
    *v.shape[:-1], 3, 3
  )


def log_cholesky(a: Tensor) -> Tensor:
  """SPD [..., n, n] -> [..., n(n+1)/2]: log of the Cholesky diagonal, then the
  strictly lower triangle row by row."""
  n = a.shape[-1]
  low = torch.linalg.cholesky_ex(a).L
  diag = torch.log(torch.diagonal(low, dim1=-2, dim2=-1))
  rows, cols = torch.tril_indices(n, n, offset=-1, device=a.device)
  return torch.cat([diag, low[..., rows, cols]], -1)
