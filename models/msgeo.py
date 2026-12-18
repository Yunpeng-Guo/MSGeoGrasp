"""Scale attention and local PCA descriptors for MSGeoGrasp."""

import torch
from torch import Tensor, nn

# Each radius (metres) is paired with its cylinder's sample count.
SCALES = ((0.0125, 16), (0.025, 24), (0.0375, 24), (0.05, 32))
FEATURE_DIM = 256
GEOMETRY_DIM = 5


def fuse_scales(features: list[Tensor], attention: nn.Module) -> Tensor:
    """Combine [B, C, M] features with one distribution over scales per seed."""
    # Stack directly in [batch, seed, scale, channel] order.
    scales = torch.stack([feature.transpose(1, 2) for feature in features], dim=2)
    weights = attention(scales).softmax(dim=2)
    return (scales * weights).sum(dim=2).transpose(1, 2).contiguous()


@torch.no_grad()
def local_geometry(grouped_xyz: Tensor, rotations: Tensor, radius: float) -> Tensor:
    """Return [B, 5, M] normals, curvature and log spread for M seed points.

    The query already rotates and normalizes coordinates by radius. Keep padded
    samples and the additional radius term in spread for checkpoint parity.
    """
    batch, _, seeds, samples = grouped_xyz.shape
    points = grouped_xyz.permute(0, 2, 3, 1).reshape(-1, samples, 3).contiguous()
    centered = points - points.mean(dim=1, keepdim=True)
    covariance = centered.transpose(1, 2) @ centered / (samples + 1e-6)
    identity = torch.eye(3, device=points.device, dtype=points.dtype)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance + 1e-4 * identity)

    # Preserve the historical sign convention using the first rotation column.
    normal = eigenvectors[:, :, 0]
    approach = rotations[..., 0].reshape(-1, 3)
    normal = normal * torch.sign((normal * approach).sum(dim=1, keepdim=True) + 1e-6)

    smallest, middle, largest = eigenvalues.unbind(dim=1)
    trace = smallest + middle + largest + 1e-6
    curvature = smallest / trace
    log_spread = torch.log1p(trace / (radius * radius + 1e-6))
    descriptor = torch.cat((normal, curvature[:, None], log_spread[:, None]), dim=1)
    return descriptor.view(batch, seeds, GEOMETRY_DIM).transpose(1, 2).contiguous()
