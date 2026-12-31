# ================================================================
# 0. Section: IMPORTS
# ================================================================
import h5py
import json

import numpy as np
import pandas as pd

from io import StringIO
from pathlib import Path

from ..actors import Atlas
from .clear_data_io import write_hdf5


# ================================================================
# 1. Section: Functions
# ================================================================
def read_hdf5_atlas(path: Path) -> Atlas:
    with h5py.File(path, "r") as f:
        look_up = f["look_up"][()]  # type: ignore
        look_up = look_up.decode() if isinstance(look_up, bytes) else str(look_up)
        return Atlas(
            data=np.asarray(f["data"]),
            hemisphere=np.asarray(f["hemisphere"]),
            tissue_template=np.asarray(f["tissue_template"]),
            confidence=np.asarray(f["confidence"]) if "confidence" in f else None,
            look_up=pd.read_json(StringIO(look_up), orient="records"),
            resolution=tuple(json.loads(f.attrs["resolution"])),  # type: ignore
            unit=tuple(json.loads(f.attrs["unit"])),  # type: ignore
            orientation=str(f.attrs["orientation"]),
        )


def write_hdf5_atlas(data: Atlas, path: Path) -> None:
    # 1. Data and frame as for any ClearData, then the atlas extras next to them
    write_hdf5(data, path)
    extras = {"hemisphere": data.hemisphere, "tissue_template": data.tissue_template}
    if data.confidence is not None:
        extras["confidence"] = data.confidence

    with h5py.File(path, "a") as f:
        for name, array in extras.items():
            f.create_dataset(name, data=array, compression="gzip", compression_opts=4)

        # 2. The look-up table as JSON records
        f.create_dataset(
            "look_up",
            data=data.look_up.to_json(orient="records"),
            dtype=h5py.string_dtype(encoding="utf-8"),
        )
        f.attrs["look_up_format"] = "json_records"
