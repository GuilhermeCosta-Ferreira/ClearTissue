# ================================================================
# 0. Section: IMPORTS
# ================================================================
from dataclasses import dataclass

from .atlas import Atlas
from .clear_volume import ClearVolume
from .clear_points import ClearPoints



# ================================================================
# 1. Section: Functions
# ================================================================
@dataclass
class SampleBatch:
    tissue: ClearVolume
    cells: ClearVolume | ClearPoints
    atlas: Atlas
