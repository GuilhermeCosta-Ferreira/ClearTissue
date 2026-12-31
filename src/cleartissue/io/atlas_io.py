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
    with h5py.File(path, "w") as f:
        f.create_dataset(
            "data",
            data=data.data,
            compression="gzip",
            compression_opts=4,
        )

        f.create_dataset(
            "hemisphere",
            data=data.hemisphere,
            compression="gzip",
            compression_opts=4,
        )

        f.create_dataset(
            "tissue_template",
            data=data.tissue_template,
            compression="gzip",
            compression_opts=4,
        )

        if data.confidence is not None:
            f.create_dataset(
                "confidence",
                data=data.confidence,
                compression="gzip",
                compression_opts=4,
            )

        look_up_json = data.look_up.to_json(orient="records")

        f.create_dataset(
            "look_up",
            data=look_up_json,
            dtype=h5py.string_dtype(encoding="utf-8"),
        )

        f.attrs["resolution"] = json.dumps(data.resolution)
        f.attrs["unit"] = json.dumps(data.unit)
        f.attrs["orientation"] = data.orientation
        f.attrs["class_name"] = data.__class__.__name__
        f.attrs["look_up_format"] = "json_records"
