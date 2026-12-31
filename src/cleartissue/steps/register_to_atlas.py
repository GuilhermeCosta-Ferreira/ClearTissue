# ================================================================
# 0. Section: IMPORTS
# ================================================================
import numpy as np
import SimpleITK as sitk

from functools import partial
from rich.progress import track
from numpy.typing import NDArray
from scipy.spatial import KDTree
from pypeline import Step, StepRegistry
from scipy.ndimage import gaussian_filter
from dataclasses import dataclass, replace
from concurrent.futures import ProcessPoolExecutor

from ..actors import SampleBatch
from ..registration import RegistrationConfig
from .utils import require_cell_volume, registrator, to_image
from ..registration.strategies import AffineRegistration, BSplineRegistration


# ================================================================
# 1. Section: STEP
# ================================================================
@StepRegistry.register("register_to_atlas")
@dataclass
class RegisterToAtlas(Step[SampleBatch, SampleBatch]):
    atlas_affine_registrator_params: dict
    atlas_warp_registrator_params: dict
    template_sigma: float = 1.0

    def run(self, data: SampleBatch) -> SampleBatch:
        # 1. Only slices where both the atlas and the tissue have something
        template = data.atlas.tissue_template
        tissue, cells = np.nan_to_num(data.tissue.data), np.nan_to_num(data.cells.data)
        slices = [
            sl for sl in range(len(template)) if template[sl].any() and tissue[sl].any()
        ]

        # 2. Blurred only for fitting: the template is grainy and the fit chases noise
        sigma = (0, self.template_sigma, self.template_sigma)
        fixed = gaussian_filter(template.astype(np.float32), sigma)
        work = partial(
            register_slice,
            affine_config=RegistrationConfig.from_dict(
                self.atlas_affine_registrator_params
            ),
            warp_config=RegistrationConfig.from_dict(
                self.atlas_warp_registrator_params
            ),
        )

        # 3. Slices are independent, so each one is a job for a worker process
        out_tissue = np.zeros(template.shape, dtype=np.float32)
        out_cells = np.zeros(template.shape, dtype=np.float32)
        with ProcessPoolExecutor(initializer=one_thread) as pool:
            results = pool.map(work, fixed[slices], tissue[slices], cells[slices])
            for sl, result in track(
                zip(slices, results), "register", len(slices), transient=True
            ):
                out_tissue[sl], out_cells[sl] = result

        return replace(
            data,
            tissue=replace(data.tissue, data=out_tissue),
            cells=replace(data.cells, data=out_cells),
        )

    def validate_input(self, data: SampleBatch) -> None:
        require_cell_volume(data)
        if data.tissue.shape[0] != data.atlas.shape[0]:
            raise ValueError(
                "Tissue and atlas must have the same number of slices: "
                "run align_to_atlas first"
            )

    def validate_output(self, output: SampleBatch) -> None: ...


# ──────────────────────────────────────────────────────
# 1.1 Subsection: Per-slice work (runs in worker processes)
# ──────────────────────────────────────────────────────
def one_thread() -> None:
    # Slices are too small for SimpleITK's threads to help; one per process is
    # as fast and makes every run give the same result
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)


def register_slice(
    fixed: NDArray,
    moving: NDArray,
    cells: NDArray,
    affine_config: RegistrationConfig,
    warp_config: RegistrationConfig,
) -> tuple[NDArray, NDArray]:
    # 1. Affine from the atlas slice to the tissue slice
    affine = registrator(AffineRegistration(), affine_config)
    affine_transform = affine.register(fixed, moving).transform

    # 2. The B-spline is fitted on the affine-moved slice...
    moved = resample(fixed, moving, affine_transform, sitk.sitkLinear)
    warp = registrator(BSplineRegistration(), warp_config).register(fixed, moved)

    # 3. ...but the original slice is resampled once, through both
    transform = sitk.CompositeTransform([affine_transform, warp.transform])

    # 4. Lanczos keeps about 3 times more detail than linear; its ringing is cut off
    # outside the moved cord outline so the tissue mask does not grow a halo
    tissue = resample(fixed, moving, transform, sitk.sitkLanczosWindowedSinc)
    inside = resample(fixed, (moving > 0).astype(float), transform, sitk.sitkLinear)
    tissue = np.clip(tissue, 0, None) * (inside >= 0.5)
    return tissue, move_cells(fixed, cells, transform)


# ──────────────────────────────────────────────────────
# 1.2 Subsection: Helper Functions
# ──────────────────────────────────────────────────────
def resample(
    fixed: NDArray, moving: NDArray, transform: sitk.Transform, interpolator: int
) -> NDArray:
    image = to_image(moving)
    out = sitk.Resample(
        image, to_image(fixed), transform, interpolator, 0.0, sitk.sitkFloat32
    )
    return sitk.GetArrayFromImage(out)


def move_cells(fixed: NDArray, cells: NDArray, transform: sitk.Transform) -> NDArray:
    # Each cell goes to the closest atlas voxel: warping it as an image copies or drops it
    out = np.zeros(fixed.shape, dtype=np.float32)
    rows, cols = np.nonzero(cells > 0)
    if not len(rows):
        return out

    # 1. Where each atlas voxel comes from in the tissue slice, as (row, col)
    field = sitk.TransformToDisplacementField(
        transform, sitk.sitkVectorFloat64, to_image(fixed).GetSize()
    )
    displacement = sitk.GetArrayFromImage(field)[..., ::-1]
    grid = np.moveaxis(np.indices(fixed.shape), 0, -1).astype(float)
    sources = (grid + displacement).reshape(-1, 2)

    # 2. Cells further than one voxel from any source fell outside the atlas slice
    distance, index = KDTree(sources).query(np.column_stack([rows, cols]))
    distance, index = np.asarray(distance), np.asarray(index)
    inside = distance <= 1
    np.add.at(out.reshape(-1), index[inside], cells[rows, cols][inside])
    return out
