# ================================================================
# 0. Section: IMPORTS
# ================================================================
import numpy as np

from pathlib import Path
from pypeline import ActorIORegistry

from .external import read_json
from .utils import read_json_generic
from .clear_volume_io import read_hdf5
from ..actors import SampleBatch, Atlas, ClearPoints


# ================================================================
# 1. Section: Functions
# ================================================================
def read_sample_batch(path: Path) -> SampleBatch:
    folder = path.parent

    # 1. Get the metadata file
    metadata_path = folder / "metadata.json"
    metadata = read_json(metadata_path)

    tissue = read_hdf5(path)

    # 2. Get's the cells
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


ActorIORegistry.add("SampleBatch", readers={".hdf5": read_sample_batch}, writers={})
