# ================================================================
# 0. Section: IMPORTS
# ================================================================
import json

from pathlib import Path



# ================================================================
# 1. Section: FUNCTIONS
# ================================================================
def read_json_generic(path: Path, dtype: type) -> list | dict:
    with open(str(path), "r", encoding="utf-8") as f:
        payload = json.load(f)

    if type(payload) is not dtype:
        raise TypeError(f"Expected {dtype.__name__} but got {type(payload).__name__}")

    return payload
