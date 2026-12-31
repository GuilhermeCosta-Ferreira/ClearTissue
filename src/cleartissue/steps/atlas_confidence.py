# ================================================================
# 0. Section: IMPORTS
# ================================================================
import numpy as np

from numpy.typing import NDArray
from pypeline import Step, StepRegistry
from dataclasses import dataclass, replace
from scipy.ndimage import distance_transform_edt

from ..actors import SampleBatch


# ================================================================
# 1. Section: STEP
# ================================================================
@StepRegistry.register("atlas_confidence")
@dataclass
class AtlasConfidence(Step[SampleBatch, SampleBatch]):
    width: float = 2.0

    def run(self, data: SampleBatch) -> SampleBatch:
        confidence = label_confidence(data.atlas.data, self.width)
        return replace(data, atlas=replace(data.atlas, confidence=confidence))

    def validate_input(self, data: SampleBatch) -> None:
        if self.width <= 0:
            raise ValueError("width must be positive (in voxels)")

    def validate_output(self, output: SampleBatch) -> None: ...


# ──────────────────────────────────────────────────────
# 1.1 Subsection: Helper Functions
# ──────────────────────────────────────────────────────
def label_confidence(labels: NDArray, width: float) -> NDArray:
    # 0.5 on a border between regions (or with the outside), 1 at `width` voxels in
    # 1. Border voxels: a different label next to them within the axial cut
    border = np.zeros(labels.shape, dtype=bool)
    for axis in (1, 2):
        step = np.diff(labels, axis=axis) != 0
        border |= np.pad(step, pad(axis, (1, 0))) | np.pad(step, pad(axis, (0, 1)))

    # 2. Distances stay inside each axial cut: the slice axis counts as infinitely far
    distance = distance_transform_edt(~border, sampling=(1e9, 1, 1))

    # 3. Ramp from 0.5 at the border to 1 at `width`; outside the atlas stays 0
    confidence = 0.5 + 0.5 * np.minimum(np.asarray(distance) / width, 1)
    return np.where(labels > 0, confidence, 0).astype(np.float32)


def pad(axis: int, sides: tuple[int, int]) -> list[tuple[int, int]]:
    widths = [(0, 0)] * 3
    widths[axis] = sides
    return widths
