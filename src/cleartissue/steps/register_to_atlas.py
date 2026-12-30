# ================================================================
# 0. Section: IMPORTS
# ================================================================
import numpy as np
import SimpleITK as sitk

from rich.progress import track
from numpy.typing import NDArray
from scipy.spatial import KDTree
from pypeline import Step, StepRegistry
from dataclasses import dataclass, replace

from ..actors import SampleBatch, ClearVolume
from ..registration import Registrator, RegistrationConfig, RegistratorResampler
from ..registration.strategies import (
    AffineRegistration,
    BSplineRegistration,
    RegistratorStrategy,
)


# ================================================================
# 1. Section: STEP
# ================================================================
@StepRegistry.register("register_to_atlas")
@dataclass
class RegisterToAtlas(Step[SampleBatch, SampleBatch]):
    atlas_affine_registrator_params: dict
    atlas_warp_registrator_params: dict
    max_retries: int = 10

    def run(self, data: SampleBatch) -> SampleBatch:
        # Fresh registrators per sample, so no setting leaks into the next one
        affine = registrator(AffineRegistration(), self.atlas_affine_registrator_params)
        warp = registrator(BSplineRegistration(), self.atlas_warp_registrator_params)

        template = data.atlas.tissue_template
        tissue = np.zeros(template.shape, dtype=np.float32)
        cells = np.zeros(template.shape, dtype=np.float32)
        for sl in track(range(template.shape[0]), "register", transient=True):
            fixed, moving = template[sl], np.nan_to_num(data.tissue.data[sl])
            if not fixed.any() or not moving.any():
                continue
            transform = find_transform(fixed, moving, affine, warp, self.max_retries)
            tissue[sl] = resample(fixed, moving, transform)
            cells[sl] = move_cells(fixed, np.nan_to_num(data.cells.data[sl]), transform)

        return replace(
            data,
            tissue=replace(data.tissue, data=tissue),
            cells=replace(data.cells, data=cells),
        )

    def validate_input(self, data: SampleBatch) -> None:
        if not isinstance(data.cells, ClearVolume):
            raise TypeError("Cells must be a volume: run regularize first")
        if data.tissue.shape != data.cells.shape:
            raise ValueError(
                f"Tissue shape {data.tissue.shape} does not match cells shape "
                f"{data.cells.shape}"
            )
        if data.tissue.shape[0] != data.atlas.shape[0]:
            raise ValueError(
                "Tissue and atlas must have the same number of slices: "
                "run align_to_atlas first"
            )

    def validate_output(self, output: SampleBatch) -> None: ...


# ──────────────────────────────────────────────────────
# 1.1 Subsection: Registration
# ──────────────────────────────────────────────────────
def find_transform(
    fixed: NDArray,
    moving: NDArray,
    affine: Registrator,
    warp: Registrator,
    max_retries: int,
) -> sitk.Transform:
    affine_result = affine.register(fixed, moving)

    best = warp.register(fixed, affine_result.registered_image)
    for _ in range(max_retries):
        if best.final_metric < -0.01:
            break
        result = warp.register(fixed, affine_result.registered_image)
        # Lower is better: the metric is negative when the images match
        if result.final_metric <= best.final_metric:
            best = result

    # Composite transforms apply the last one first: warp, then affine
    return sitk.CompositeTransform([affine_result.transform, best.transform])


def resample(fixed: NDArray, moving: NDArray, transform: sitk.Transform) -> NDArray:
    # Linear and float, so the tissue keeps its grey levels and does not go blocky
    image = sitk.Resample(
        to_image(moving),
        to_image(fixed),
        transform,
        sitk.sitkLinear,
        0.0,
        sitk.sitkFloat32,
    )
    return sitk.GetArrayFromImage(image)


def move_cells(fixed: NDArray, cells: NDArray, transform: sitk.Transform) -> NDArray:
    out = np.zeros(fixed.shape, dtype=np.float32)
    rows, cols = np.nonzero(cells > 0)
    if not len(rows):
        return out

    # Where each atlas voxel comes from in the tissue slice, as (row, col)
    field = sitk.TransformToDisplacementField(
        transform, sitk.sitkVectorFloat64, to_image(fixed).GetSize()
    )
    displacement = sitk.GetArrayFromImage(field)[..., ::-1]
    grid = np.moveaxis(np.indices(fixed.shape), 0, -1).astype(float)
    sources = (grid + displacement).reshape(-1, 2)

    # Cells further than one voxel from any source fell outside the atlas slice
    distance, index = KDTree(sources).query(np.column_stack([rows, cols]))
    distance, index = np.asarray(distance), np.asarray(index)
    inside = distance <= 1
    np.add.at(out.reshape(-1), index[inside], cells[rows, cols][inside])
    return out


def to_image(array: NDArray) -> sitk.Image:
    return sitk.GetImageFromArray(array.astype(np.float32))


def registrator(strategy: RegistratorStrategy, params: dict) -> Registrator:
    return Registrator(
        strategy=strategy,
        resampler=RegistratorResampler(),
        config=RegistrationConfig.from_dict(params),
    )
