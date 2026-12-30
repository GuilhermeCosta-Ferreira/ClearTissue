# ================================================================
# 0. Section: IMPORTS
# ================================================================
import h5py
import json

import numpy as np

from pathlib import Path

from ..actors import ClearVolume


# ================================================================
# 1. Section: Functions
# ================================================================
def read_hdf5(path: Path) -> ClearVolume:
    with h5py.File(path, "r") as f:
        data = np.asarray(f["data"])
        resolution = tuple(json.loads(f.attrs["resolution"]))  # type: ignore
        unit = tuple(json.loads(f.attrs["unit"]))  # type: ignore
        orientation = str(f.attrs["orientation"])

    return ClearVolume(
        data=data,
        resolution=resolution,
        unit=unit,
        orientation=orientation,
    )
