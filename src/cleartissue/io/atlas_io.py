# ================================================================
# 0. Section: IMPORTS
# ================================================================
import h5py
import json

from pathlib import Path

from ..actors import Atlas


# ================================================================
# 1. Section: Functions
# ================================================================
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
