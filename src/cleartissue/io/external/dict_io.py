# ================================================================
# 0. Section: IMPORTS
# ================================================================
import json

from pathlib import Path


# ================================================================
# 1. Section: Functions
# ================================================================
def read_json(path: Path) -> dict:
    with open(str(path), "r", encoding="utf-8") as f:
        payload = json.load(f)

    if type(payload) is not dict:
        raise TypeError(f"Expected {dict.__name__} but got {type(payload).__name__}")

    return payload
