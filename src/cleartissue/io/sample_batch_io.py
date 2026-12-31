# ================================================================
# 0. Section: IMPORTS
# ================================================================
import numpy as np
import nibabel as nib

from pathlib import Path
from numpy.typing import NDArray
from pypeline import ActorIORegistry

from .external import read_json
from .utils import read_json_generic
from ..constants import WORLD_AXIS, TO_MM
from .clear_data_io import read_hdf5, write_hdf5
from .atlas_io import read_hdf5_atlas, write_hdf5_atlas
from ..actors import SampleBatch, Atlas, ClearData, ClearPoints, ClearVolume


# ================================================================
# 1. Section: Functions
# ================================================================
def read_sample_batch(path: Path) -> SampleBatch:
    folder = path.parent

    # HDF5 holds plain ClearData; steps check for the real actor class
    tissue = ClearVolume(**vars(read_hdf5(path)))

    # A. A saved step keeps its cells and atlas as HDF5 next to the tissue
    saved_cells = folder / "sc_sample_cells.hdf5"
    saved_atlas = folder / "allen_cord_20um.hdf5"
    if saved_cells.exists() and saved_atlas.exists():
        fields = vars(read_hdf5(saved_cells))
        # Cells are (N, 3) points before regularize and a volume after
        is_points = fields["data"].ndim == 2
        cells = ClearPoints(**fields) if is_points else ClearVolume(**fields)
        return SampleBatch(tissue, cells, read_hdf5_atlas(saved_atlas))

    # 1. Get the metadata file
    metadata_path = folder / "metadata.json"
    metadata = read_json(metadata_path)

    # 2. Get the cells
    cells_path = folder / "sc_sample_cells.json"
    cells = ClearPoints(
        data=np.asarray(read_json_generic(cells_path, list)),
        resolution=metadata["cells_resolution"],
        unit=metadata["cells_unit"],
        orientation=metadata["cells_orientation"],
    )

    # 3. Gets the atlas (loader setting when pypeline gets updated)
    atlas = Atlas.from_name("allen_cord_20um", unit=metadata["atlas_unit"])

    return SampleBatch(tissue, cells, atlas)


def write_sample_batch(data: SampleBatch, path: Path) -> None:
    folder = path.parent

    tissue_path = folder / "sc_sample_tissue.hdf5"
    write_hdf5(data.tissue, tissue_path)

    cells_path = folder / "sc_sample_cells.hdf5"
    write_hdf5(data.cells, cells_path)

    atlas_path = folder / "allen_cord_20um.hdf5"
    write_hdf5_atlas(data.atlas, atlas_path)


def write_nifti_sample_batch(data: SampleBatch, path: Path) -> None:
    # Siblings share the stem, so pypeline moves them together with `path`
    stem = path.name.removesuffix(".nii.gz")
    sibling = lambda name: path.with_name(f"{stem}_{name}.nii.gz")

    write_nifti(data.tissue.data, data.tissue, path)
    if isinstance(data.cells, ClearVolume):
        write_nifti(data.cells.data, data.cells, sibling("cells"))
    write_nifti(data.atlas.data, data.atlas, sibling("atlas"))
    write_nifti(data.atlas.hemisphere, data.atlas, sibling("hemisphere"))
    if data.atlas.confidence is not None:
        write_nifti(data.atlas.confidence, data.atlas, sibling("confidence"))


ActorIORegistry.add(
    "SampleBatch",
    readers={".hdf5": read_sample_batch},
    writers={".hdf5": write_sample_batch, ".gz": write_nifti_sample_batch},
)


# ──────────────────────────────────────────────────────
# 1.1 Subsection: Helper Functions
# ──────────────────────────────────────────────────────
def write_nifti(array: NDArray, frame: ClearData, path: Path) -> None:
    """Save `array` placed in space by the resolution, unit and orientation of `frame`."""
    image = nib.Nifti1Image(nifti_dtype(array), affine(frame))
    nib.save(image, path)


def affine(frame: ClearData) -> NDArray:
    matrix = np.diag([0.0, 0.0, 0.0, 1.0])
    for axis, (letter, res, unit) in enumerate(
        zip(frame.orientation, frame.resolution, frame.unit)
    ):
        world, sign = WORLD_AXIS[letter]
        matrix[world, axis] = sign * res * TO_MM[unit]
    return matrix


def nifti_dtype(array: NDArray) -> NDArray:
    # Viewers handle int64/float64 poorly, so shrink to the smallest exact type
    if array.dtype == np.bool_:
        return array.astype(np.uint8)
    if array.dtype == np.float64:
        return array.astype(np.float32)
    if np.issubdtype(array.dtype, np.integer) and array.size:
        smallest = np.result_type(
            np.min_scalar_type(array.min()), np.min_scalar_type(array.max())
        )
        return array.astype(smallest)
    return array
