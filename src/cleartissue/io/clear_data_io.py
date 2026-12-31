# ================================================================
# 0. Section: IMPORTS
# ================================================================
import h5py
import json

import numpy as np

from pathlib import Path

from ..actors import ClearData


# ================================================================
# 1. Section: Functions
# ================================================================
def read_hdf5(path: Path) -> ClearData:
    with h5py.File(path, "r") as f:
        data = np.asarray(f["data"])
        resolution = tuple(json.loads(f.attrs["resolution"]))  # type: ignore
        unit = tuple(json.loads(f.attrs["unit"]))  # type: ignore
        orientation = str(f.attrs["orientation"])

    return ClearData(
        data=data,
        resolution=resolution,
        unit=unit,
        orientation=orientation,
    )


def write_hdf5(data: ClearData, path: Path) -> None:
    with h5py.File(path, "w") as f:
        f.create_dataset(
            "data",
            data=data.data,
            compression="gzip",
            compression_opts=4,
        )

        f.attrs["resolution"] = json.dumps(data.resolution)
        f.attrs["unit"] = json.dumps(data.unit)
        f.attrs["orientation"] = data.orientation
        f.attrs["class_name"] = data.__class__.__name__
