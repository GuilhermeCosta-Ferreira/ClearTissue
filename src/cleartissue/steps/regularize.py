# ================================================================
# 0. Section: IMPORTS
# ================================================================
import numpy as np

from scipy.ndimage import zoom
from numpy.typing import NDArray
from pypeline import Step, StepRegistry
from dataclasses import dataclass, replace

from ..actors import SampleBatch, ClearPoints, ClearVolume


# ================================================================
# 1. Section: STEP
# ================================================================
@StepRegistry.register("regularize")
@dataclass
class Regularize(Step[SampleBatch, SampleBatch]):
    def run(self, data: SampleBatch) -> SampleBatch:
        # 1. Extract the data from the sample batch
        atlas = data.atlas
        tissue = data.tissue
        points = data.cells

        # 2. Convert the atlas by resampling
        atlas_data = resample_to_isotropic(
            atlas.data, atlas.resolution, tissue.resolution[0], True
        )
        hemispheres = resample_to_isotropic(
            atlas.hemisphere, atlas.resolution, tissue.resolution[0], True
        )
        tissue_template = resample_to_isotropic(
            atlas.tissue_template, atlas.resolution, tissue.resolution[0], False
        )
        atlas = replace(
            atlas,
            data=atlas_data,
            hemisphere=hemispheres,
            tissue_template=tissue_template,
            resolution=tissue.resolution,
        )

        # 3. Convert points by scaling back
        scaling_factor = np.round(
            np.asarray(points.resolution) / np.asarray(tissue.resolution), 5
        )
        scaled_points = scale_points(points.data, scaling_factor)
        points_as_volume = get_points_as_volume(scaled_points, tissue.shape)
        points = ClearVolume(
            data=points_as_volume,
            resolution=tissue.resolution,
            unit=points.unit,
            orientation=points.orientation,
        )

        return replace(data, atlas=atlas, cells=points)

    def validate_input(self, data: SampleBatch) -> None:
        if np.unique(data.tissue.resolution).size != 1:
            raise ValueError(
                f"Tissue should be isotropic, right now it is {data.tissue.resolution}"
            )

        if tuple(data.tissue.unit) != tuple(data.cells.unit):
            raise ValueError(
                f"Tissue unit {data.tissue.unit} does not match cells unit {data.cells.unit}"
            )

        if type(data.cells) is not ClearPoints:
            raise TypeError(
                "This step needs to be applied before any conversion of points"
            )

    def validate_output(self, output: SampleBatch) -> None: ...


# ──────────────────────────────────────────────────────
# 1.1 Subsection: Helper Functions
# ──────────────────────────────────────────────────────
def resample_to_isotropic(
    volume: NDArray,
    old_resolution_um: tuple[float, float, float] | NDArray,
    target_resolution_um: float,
    is_label: bool = False,
) -> NDArray:
    # 1. Obtain the zoom factors for resampling
    old_resolution_um = np.asarray(old_resolution_um, dtype=float)
    zoom_factors = old_resolution_um / target_resolution_um

    # 2. Makes sure we conserve label consistency
    order = 0 if is_label else 1

    # 3. Perform the resampling
    resampled = zoom(volume, zoom_factors, order=order)
    resampled = np.asarray(resampled, dtype=volume.dtype)

    return resampled


def get_points_as_volume(
    points: NDArray,
    volume_shape: tuple[int, int, int] | NDArray,
) -> NDArray:
    # 1. Colapses the points into voxel coordinates
    points_int = points.astype(int)
    volume_shape = np.asarray(volume_shape, dtype=int)

    # 2. Selects only the points inside the volume
    valid_mask = np.all(
        (points_int >= 0) & (points_int < volume_shape),
        axis=1,
    )
    valid_points = points_int[valid_mask]

    # 3. Builds the volume
    volume = np.zeros(volume_shape, dtype=int)
    for p in valid_points:
        volume[p[0], p[1], p[2]] += 1

    return volume


def scale_points(
    points: NDArray, scale: tuple[float, float, float] | NDArray
) -> NDArray:
    # A. Makes sure the input has the correct shape
    if points.shape[1] != len(scale):
        raise ValueError(
            "Points and Scale should have the same dim"
            f"Points ({points.shape} and Scale ({len(scale)}))"
        )

    # 1. Applies the scalling for each dimension
    original_shape = points.shape
    dims = original_shape[1]
    for dim in range(dims):
        points[:, dim] = np.round(points[:, dim] * scale[dim]).astype(int)

    # B. Check if output has shape and content valid
    if points.shape != original_shape:
        raise RuntimeError("Scaled points changed shape unexpectedly")
    if not np.isfinite(points).all():
        raise RuntimeError("Scaled points contain non-finite values")

    return points
