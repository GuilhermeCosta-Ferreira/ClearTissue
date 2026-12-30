# ================================================================
# 0. Section: IMPORTS
# ================================================================
import numpy as np

from numpy.typing import NDArray
from pypeline import Step, StepRegistry
from dataclasses import dataclass, replace

from ..actors import SampleBatch, ClearVolume


# ================================================================
# 1. Section: STEP
# ================================================================
@StepRegistry.register("trim_empty")
@dataclass
class TrimEmpty(Step[SampleBatch, SampleBatch]):
    def run(self, data: SampleBatch) -> SampleBatch:
        # Box found on the tissue only, so cells stay on its grid; atlas untouched
        box = bounding_box(data.tissue.data)
        return replace(
            data,
            tissue=replace(data.tissue, data=data.tissue.data[box]),
            cells=replace(data.cells, data=data.cells.data[box]),
        )

    def validate_input(self, data: SampleBatch) -> None:
        if not isinstance(data.cells, ClearVolume):
            raise TypeError("Cells must be a volume: run regularize first")
        if data.tissue.shape != data.cells.shape:
            raise ValueError(
                f"Tissue shape {data.tissue.shape} does not match cells shape "
                f"{data.cells.shape}"
            )
        if not np.any(data.tissue.data != 0):
            raise ValueError("Tissue is empty: there is nothing to trim to")

    def validate_output(self, output: SampleBatch) -> None: ...


# ──────────────────────────────────────────────────────
# 1.1 Subsection: Helper Functions
# ──────────────────────────────────────────────────────
def bounding_box(volume: NDArray) -> tuple[slice, slice, slice]:
    mask = volume != 0
    box = []
    for axis in range(3):
        # Projecting the mask on one axis is cheaper than listing every voxel
        others = tuple(a for a in range(3) if a != axis)
        hits = np.flatnonzero(mask.any(axis=others))
        box.append(slice(int(hits[0]), int(hits[-1]) + 1))
    return box[0], box[1], box[2]
