# ================================================================
# 0. Section: IMPORTS
# ================================================================
import numpy as np

from typing import cast
from pathlib import Path
from pypeline import ActorIORegistry

from .external import read_json
from .utils import read_json_generic
from .atlas_io import write_hdf5_atlas
from .clear_data_io import read_hdf5, write_hdf5
from ..actors import SampleBatch, Atlas, ClearPoints, ClearVolume


# ================================================================
# 1. Section: Functions
# ================================================================
def read_sample_batch(path: Path) -> SampleBatch:
    folder = path.parent

    # 1. Get the metadata file
    metadata_path = folder / "metadata.json"
    metadata = read_json(metadata_path)

    tissue = cast(ClearVolume, read_hdf5(path))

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


ActorIORegistry.add("SampleBatch", readers={".hdf5": read_sample_batch}, writers={".hdf5": write_sample_batch})
