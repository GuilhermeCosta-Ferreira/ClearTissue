# ================================================================
# 0. Section: IMPORTS
# ================================================================
import numpy as np

from pypeline import Step, StepRegistry
from dataclasses import dataclass, replace

from ..constants import AXIS_GROUP
from ..actors import SampleBatch, ClearData, ClearVolume


# ================================================================
# 1. Section: STEP
# ================================================================
@StepRegistry.register("orient")
@dataclass
class Orient(Step[SampleBatch, SampleBatch]):
    def run(self, data: SampleBatch) -> SampleBatch:
        target = data.atlas.orientation
        return replace(
            data,
            tissue=orient(data.tissue, target),
            cells=orient(data.cells, target),
        )

    def validate_input(self, data: SampleBatch) -> None:
        if not isinstance(data.cells, ClearVolume):
            raise TypeError("Cells must be a volume: run regularize first")

    def validate_output(self, output: SampleBatch) -> None: ...


# ──────────────────────────────────────────────────────
# 1.1 Subsection: Helper Functions
# ──────────────────────────────────────────────────────
def orient[T: ClearData](actor: T, target: str) -> T:
    source = actor.orientation
    if source == target:
        return actor

    # 1. For each target axis, the source axis of the same pair (a/p, s/i, r/l)
    groups = [AXIS_GROUP[letter] for letter in source]
    p0, p1, p2 = (groups.index(AXIS_GROUP[letter]) for letter in target)
    flips = tuple(i for i, s in enumerate((p0, p1, p2)) if source[s] != target[i])

    # 2. Same permutation for the array and its per-axis values
    res, unit = actor.resolution, actor.unit
    return replace(
        actor,
        data=np.flip(np.transpose(actor.data, (p0, p1, p2)), axis=flips),
        resolution=(res[p0], res[p1], res[p2]),
        unit=(unit[p0], unit[p1], unit[p2]),
        orientation=target,
    )
