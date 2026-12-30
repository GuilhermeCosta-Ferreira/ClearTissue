# ================================================================
# 0. Section: IMPORTS
# ================================================================
from numpy.typing import NDArray
from dataclasses import dataclass



# ================================================================
# 1. Section: Functions
# ================================================================
@dataclass
class ClearData:
    data: NDArray
    resolution: tuple[float, float, float]
    unit: tuple[str, str, str]
    orientation: str

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.data.shape
