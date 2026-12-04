from __future__ import annotations

import math

import torch
from torch import nn


class FourierFeatures(nn.Module):
    """Sinusoidal positional encoding [sin(2^k * pi * x), cos(2^k * pi * x)] for k in 0..n_bands-1."""

    freqs: torch.Tensor

    def __init__(self, in_dim: int, n_bands: int = 8) -> None:
        super().__init__()
        if in_dim < 1:
            raise ValueError(f"in_dim must be >= 1, got {in_dim}.")
        if n_bands < 1:
            raise ValueError(f"n_bands must be >= 1, got {n_bands}.")
        self.in_dim = in_dim
        self.n_bands = n_bands
        freqs = torch.pow(2.0, torch.arange(n_bands, dtype=torch.float32)) * math.pi
        self.register_buffer("freqs", freqs, persistent=False)

    @property
    def out_dim(self) -> int:
        return self.in_dim * 2 * self.n_bands

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode `[..., in_dim]` coordinates into `[..., in_dim * 2 * n_bands]` Fourier features."""
        if x.shape[-1] != self.in_dim:
            raise ValueError(f"Expected last dimension {self.in_dim}, got {x.shape[-1]}.")
        # Compute trig in fp32 for numerical stability under bf16/fp16 autocast (R-BE-6).
        angles = x.float().unsqueeze(-1) * self.freqs  # [..., in_dim, n_bands]
        encoded = torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)  # [..., in_dim, 2 * n_bands]
        return encoded.reshape(*x.shape[:-1], self.out_dim).to(dtype=x.dtype)


class PriorGeometryMLP(nn.Module):
    """Tower 1 geometry embedding MLP G1(theta, z, u, v, view_type) -> D (R-T1-1).

    Replaces NaN coordinate entries (e.g., `z = NaN` for rotated projections) with 0.0
    using `torch.isnan` + `torch.where` (no host sync, R-BE-5), zeroes their Fourier terms,
    and injects a learned per-coordinate missing-flag embedding alongside a learned
    `view_type` embedding (`0=flat, 1=projection, 2=shell`).
    """

    def __init__(
        self,
        dim: int,
        n_bands: int = 8,
        hidden_dim: int | None = None,
        view_type_dim: int = 16,
        missing_dim: int = 16,
        num_view_types: int = 3,
    ) -> None:
        super().__init__()
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}.")
        self.dim = dim
        self.in_coords = 4
        self.n_bands = n_bands
        self.fourier = FourierFeatures(in_dim=self.in_coords, n_bands=n_bands)
        self.missing_embed = nn.Parameter(torch.randn(self.in_coords, missing_dim) * 0.02)
        self.view_type_embed = nn.Embedding(num_view_types, view_type_dim)

        mlp_in = self.fourier.out_dim + missing_dim + view_type_dim
        mlp_hidden = hidden_dim if hidden_dim is not None else dim
        self.mlp = nn.Sequential(
            nn.Linear(mlp_in, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, dim),
        )

    def forward(self, coords: torch.Tensor, view_type: torch.Tensor) -> torch.Tensor:
        """Embed prior token geometry.

        Args:
            coords:    `[..., 4]` float tensor `(theta, z, u, v)` (NaN allowed for missing values).
            view_type: `[...]` integer tensor with values in `{0, 1, 2}`.
        Returns:
            Geometry embeddings `[..., dim]`.
        """
        if coords.shape[-1] != self.in_coords:
            raise ValueError(f"PriorGeometryMLP expects coords[..., 4], got shape {tuple(coords.shape)}.")
        target_dtype = self.mlp[0].weight.dtype

        coords_f32 = coords.float()
        is_missing = torch.isnan(coords_f32)  # [..., 4] bool, no host sync
        safe_coords = torch.where(is_missing, torch.zeros_like(coords_f32), coords_f32)

        ff = self.fourier(safe_coords)  # [..., 4 * 2 * n_bands] fp32
        valid_mask = (~is_missing).to(dtype=ff.dtype).unsqueeze(-1)  # [..., 4, 1]
        ff = (ff.view(*coords.shape[:-1], self.in_coords, 2 * self.n_bands) * valid_mask).reshape(
            *coords.shape[:-1], self.fourier.out_dim
        )

        missing_flags = is_missing.to(dtype=target_dtype)  # [..., 4]
        missing_feat = torch.matmul(missing_flags, self.missing_embed.to(dtype=target_dtype))
        vt_feat = self.view_type_embed(view_type.long()).to(dtype=target_dtype)

        features = torch.cat((ff.to(dtype=target_dtype), missing_feat, vt_feat), dim=-1)
        return self.mlp(features)


class LiveGeometryMLP(nn.Module):
    """Tower 2 geometry embedding MLP G2(z, u, v) -> D (R-T1-1).

    Replaces any NaN coordinates with 0.0 via `torch.isnan` + `torch.where` (R-BE-5)
    and adds a learned per-coordinate missing-flag embedding before the 2-layer MLP.
    """

    def __init__(
        self,
        dim: int,
        n_bands: int = 8,
        hidden_dim: int | None = None,
        missing_dim: int = 16,
    ) -> None:
        super().__init__()
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}.")
        self.dim = dim
        self.in_coords = 3
        self.n_bands = n_bands
        self.fourier = FourierFeatures(in_dim=self.in_coords, n_bands=n_bands)
        self.missing_embed = nn.Parameter(torch.randn(self.in_coords, missing_dim) * 0.02)

        mlp_in = self.fourier.out_dim + missing_dim
        mlp_hidden = hidden_dim if hidden_dim is not None else dim
        self.mlp = nn.Sequential(
            nn.Linear(mlp_in, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, dim),
        )

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """Embed live slice patch geometry.

        Args:
            coords: `[..., 3]` float tensor `(z, u, v)`.
        Returns:
            Geometry embeddings `[..., dim]`.
        """
        if coords.shape[-1] != self.in_coords:
            raise ValueError(f"LiveGeometryMLP expects coords[..., 3], got shape {tuple(coords.shape)}.")
        target_dtype = self.mlp[0].weight.dtype

        coords_f32 = coords.float()
        is_missing = torch.isnan(coords_f32)  # [..., 3] bool, no host sync
        safe_coords = torch.where(is_missing, torch.zeros_like(coords_f32), coords_f32)

        ff = self.fourier(safe_coords)  # [..., 3 * 2 * n_bands] fp32
        valid_mask = (~is_missing).to(dtype=ff.dtype).unsqueeze(-1)  # [..., 3, 1]
        ff = (ff.view(*coords.shape[:-1], self.in_coords, 2 * self.n_bands) * valid_mask).reshape(
            *coords.shape[:-1], self.fourier.out_dim
        )

        missing_flags = is_missing.to(dtype=target_dtype)
        missing_feat = torch.matmul(missing_flags, self.missing_embed.to(dtype=target_dtype))

        features = torch.cat((ff.to(dtype=target_dtype), missing_feat), dim=-1)
        return self.mlp(features)


def _normalized_patch_uv(
    grid_h: int,
    grid_w: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return flattened row-major patch-center `(u, v)` coordinates in `[-1, 1]` of shape `[grid_h * grid_w]`."""
    if grid_h < 1 or grid_w < 1:
        raise ValueError(f"grid_h and grid_w must be >= 1, got ({grid_h}, {grid_w}).")
    v_1d = ((torch.arange(grid_h, device=device, dtype=torch.float32) + 0.5) / float(grid_h)) * 2.0 - 1.0
    u_1d = ((torch.arange(grid_w, device=device, dtype=torch.float32) + 0.5) / float(grid_w)) * 2.0 - 1.0
    vv, uu = torch.meshgrid(v_1d, u_1d, indexing="ij")
    return uu.reshape(-1).to(dtype=dtype), vv.reshape(-1).to(dtype=dtype)


def build_live_geometry(
    z_mm: torch.Tensor,
    grid_h: int,
    grid_w: int,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Build live-slice patch coordinates `[B, M, 3]` = `(z, u, v)` with `(u, v)` in `[-1, 1]`.

    Args:
        z_mm:   1D tensor `[B]` of physical slice positions in mm.
        grid_h: Patch grid height (`H2 // patch_size`).
        grid_w: Patch grid width (`W2 // patch_size`).
        device: Optional target device (defaults to `z_mm.device`).
        dtype:  Optional target dtype (defaults to `z_mm.dtype`).
    Returns:
        Coordinate tensor `[B, grid_h * grid_w, 3]`.
    """
    if z_mm.ndim != 1:
        raise ValueError(f"z_mm must be a 1D tensor [B], got shape {tuple(z_mm.shape)}.")
    target_device = torch.device(device) if device is not None else z_mm.device
    target_dtype = dtype if dtype is not None else z_mm.dtype

    batch_size = z_mm.shape[0]
    num_patches = grid_h * grid_w
    u_flat, v_flat = _normalized_patch_uv(grid_h, grid_w, device=target_device, dtype=target_dtype)

    z_grid = z_mm.to(device=target_device, dtype=target_dtype).view(batch_size, 1).expand(batch_size, num_patches)
    u_grid = u_flat.view(1, num_patches).expand(batch_size, num_patches)
    v_grid = v_flat.view(1, num_patches).expand(batch_size, num_patches)
    return torch.stack((z_grid, u_grid, v_grid), dim=-1)


def build_prior_token_geometry(
    view_geom: torch.Tensor,
    grid_h: int,
    grid_w: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand per-view metadata `[V, 4]` into per-patch prior coordinates and view types.

    Args:
        view_geom: `[V, 4]` float tensor `(theta_rad, z_mm_or_nan, view_type, scale)`.
        grid_h:    Patch grid height (`H1 // patch_size`).
        grid_w:    Patch grid width (`W1 // patch_size`).
    Returns:
        Tuple `(coords, view_types)` where:
            - `coords` has shape `[V * R0, 4]` with columns `(theta, z, u, v)` and `(u, v)` in `[-1, 1]`.
            - `view_types` has shape `[V * R0]` (`torch.long`) with values in `{0, 1, 2}`.
    """
    if view_geom.ndim != 2 or view_geom.shape[1] != 4:
        raise ValueError(f"view_geom must have shape [V, 4], got {tuple(view_geom.shape)}.")
    num_views = view_geom.shape[0]
    r0 = grid_h * grid_w
    u_flat, v_flat = _normalized_patch_uv(grid_h, grid_w, device=view_geom.device, dtype=view_geom.dtype)

    theta = view_geom[:, 0:1].expand(num_views, r0)
    z = view_geom[:, 1:2].expand(num_views, r0)
    u = u_flat.view(1, r0).expand(num_views, r0)
    v = v_flat.view(1, r0).expand(num_views, r0)
    coords = torch.stack((theta, z, u, v), dim=-1).reshape(num_views * r0, 4)

    view_types = torch.round(view_geom[:, 2]).to(dtype=torch.long).view(num_views, 1).expand(num_views, r0)
    return coords, view_types.reshape(num_views * r0)


__all__ = [
    "FourierFeatures",
    "LiveGeometryMLP",
    "PriorGeometryMLP",
    "build_live_geometry",
    "build_prior_token_geometry",
]
