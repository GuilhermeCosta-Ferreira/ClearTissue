# ================================================================
# 0. Section: IMPORTS
# ================================================================
import numpy as np

from numpy.typing import NDArray
from pypeline import Step, StepRegistry
from scipy.ndimage import map_coordinates
from dataclasses import dataclass, replace

from ..actors import SampleBatch, ClearVolume


# ================================================================
# 1. Section: STEP
# ================================================================
@StepRegistry.register("stretch")
@dataclass
class Stretch(Step[SampleBatch, SampleBatch]):
    smooth_window_size: int = 25

    def run(self, data: SampleBatch) -> SampleBatch:
        # 1. Both volumes follow the tissue's centerline so cells stay on its grid
        centers = get_centerline(data.tissue.data)
        directions = smooth_derivative(centers, self.smooth_window_size)
        centers, directions = even_spacing(centers, directions)

        tissue = stretch(data.tissue.data, centers, directions)
        cells = stretch(data.cells.data, centers, directions)
        return replace(
            data,
            tissue=replace(data.tissue, data=tissue),
            cells=replace(data.cells, data=cells),
        )

    def validate_input(self, data: SampleBatch) -> None:
        if self.smooth_window_size % 2 == 0:
            raise ValueError(
                f"smooth_window_size must be odd, got {self.smooth_window_size}"
            )
        if not isinstance(data.cells, ClearVolume):
            raise TypeError("Cells must be a volume: run regularize first")
        if not np.any(data.tissue.data > 0):
            raise ValueError("Tissue is empty: there is no centerline to follow")

    def validate_output(self, output: SampleBatch) -> None: ...


# ──────────────────────────────────────────────────────
# 1.1 Subsection: Helper Functions
# ──────────────────────────────────────────────────────
def get_centerline(volume: NDArray, momentum: float = 0.25) -> NDArray:
    """Cord centre `(slice, row, col)` of every slice, shape `(N, 3)`."""
    # 1. Mask centroid per slice, pulled towards the previous centre to smooth it
    centers = np.full((volume.shape[0], 2), np.nan)
    for sl, mask in enumerate(volume > 0):
        if not mask.any():
            continue
        center = np.argwhere(mask).mean(axis=0)
        if sl > 0 and not np.isnan(centers[sl - 1]).any():
            center = center * (1 - momentum) + centers[sl - 1] * momentum
        centers[sl] = np.round(center)

    # 2. Slices without tissue take the centre interpolated from their neighbours
    slices = np.arange(volume.shape[0])
    valid = ~np.isnan(centers[:, 0])
    rows, cols = (
        np.round(np.interp(slices, slices[valid], c[valid])) for c in centers.T
    )
    return np.column_stack((slices, rows, cols))


def smooth_derivative(centers: NDArray, window: int) -> NDArray:
    # 1. Box filter per coordinate; edge padding keeps one value per slice
    kernel = np.ones(window) / window
    padded = np.pad(centers, ((window // 2,), (0,)), mode="edge")
    smoothed = np.column_stack([np.convolve(c, kernel, mode="valid") for c in padded.T])

    # 2. Points from each slice to the previous one; the first copies the second
    direction = np.zeros_like(smoothed)
    direction[1:] = smoothed[:-1] - smoothed[1:]
    direction[0] = direction[1]
    return direction


def even_spacing(centers: NDArray, directions: NDArray) -> tuple[NDArray, NDArray]:
    """Resample the centerline to one point per voxel of length along it."""
    # 1. One cut per image slice skips cord in the bends, so cut by distance instead
    distance = np.concatenate(
        ([0.0], np.cumsum(np.linalg.norm(directions[1:], axis=1)))
    )
    even = np.arange(0.0, distance[-1], 1.0)

    # 2. Interpolates every coordinate at those distances
    def resample(values: NDArray) -> NDArray:
        return np.column_stack([np.interp(even, distance, c) for c in values.T])

    return resample(centers), resample(directions)


def stretch(volume: NDArray, centers: NDArray, directions: NDArray) -> NDArray:
    """Resample every slice on the plane perpendicular to the centerline."""
    _, height, width = volume.shape
    U, V = np.meshgrid(
        np.arange(width) - (width - 1) / 2, np.arange(height) - (height - 1) / 2
    )

    stretched = np.zeros((len(centers), height, width), dtype=volume.dtype)
    for sl, (center, direction) in enumerate(zip(centers, directions)):
        u, v = plane_basis(direction)
        coords = center[:, None, None] + u[:, None, None] * U + v[:, None, None] * V
        stretched[sl] = map_coordinates(
            volume, coords, order=0, mode="constant", cval=np.nan
        )
    return stretched


def plane_basis(direction: NDArray) -> tuple[NDArray, NDArray]:
    # The direction always moves along axis 0, so it is never parallel to axis 1
    normal = direction / np.linalg.norm(direction)
    u = np.array([0.0, 1.0, 0.0]) - normal[1] * normal
    u = u / np.linalg.norm(u)
    v = np.cross(normal, u)
    return u, v / np.linalg.norm(v)
