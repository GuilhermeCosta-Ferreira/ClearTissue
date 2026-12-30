# ================================================================
# 0. Section: IMPORTS
# ================================================================
import numpy as np

from numpy.typing import NDArray
from collections.abc import Sequence
from pypeline import Step, StepRegistry
from dataclasses import dataclass, replace
from cleartissue.constants import AXIS_GROUP

from ..actors import SampleBatch, ClearPoints, ClearVolume


# ================================================================
# 1. Section: STEP
# ================================================================
@StepRegistry.register("orient")
@dataclass
class Orient(Step[SampleBatch, SampleBatch]):
    def run(self, data: SampleBatch) -> SampleBatch:
        target_orientation = data.atlas.orientation

        tissue = orient_volume(data.tissue, target_orientation)
        cells = orient_volume(data.cells, target_orientation)

        return replace(data, tissue=tissue, cells=cells)


    def validate_input(self, data: SampleBatch) -> None: ...

    def validate_output(self, output: SampleBatch) -> None: ...


# ──────────────────────────────────────────────────────
# 1.1 Subsection: Helper Functions
# ──────────────────────────────────────────────────────
def orient_volume(data: ClearVolume | ClearPoints, target_orientation: str) -> ClearVolume:
    if isinstance(data, ClearPoints):
      raise TypeError("No ClearPoints here pls")

    source_orientation = data.orientation

    if source_orientation == target_orientation:
        return data

    reoriented_tissue = replace(data,
        data=reorient_array(
            data.data,
            source_orientation,
            target_orientation,
        ),
        resolution=reorient_tuple(
            data.resolution,
            source_orientation,
            target_orientation,
        ),
        unit=reorient_tuple(
            data.unit,
            source_orientation,
            target_orientation,
        ),
        orientation=target_orientation,
    )

    return reoriented_tissue

def reorient_array(
    data: NDArray,
    source_orientation: str,
    target_orientation: str,
) -> NDArray:
    permutation, flips = get_orientation_transform(
        source_orientation,
        target_orientation,
    )

    reoriented = np.transpose(data, axes=permutation)

    for axis, should_flip in enumerate(flips):
        if should_flip:
            reoriented = np.flip(reoriented, axis=axis)

    return reoriented

def reorient_tuple(
    values: Sequence,
    source_orientation: str,
    target_orientation: str,
) -> tuple:
    permutation, _ = get_orientation_transform(
        source_orientation,
        target_orientation,
    )

    return tuple(values[i] for i in permutation)

def get_orientation_transform(
    source_orientation: str,
    target_orientation: str,
) -> tuple[tuple[int, int, int], tuple[bool, bool, bool]]:
    source_groups = [AXIS_GROUP[axis] for axis in source_orientation]

    permutation: list[int] = []
    flips: list[bool] = []

    for target_axis in target_orientation:
        target_group = AXIS_GROUP[target_axis]

        source_axis_index = source_groups.index(target_group)

        permutation.append(source_axis_index)
        flips.append(source_orientation[source_axis_index] != target_axis)

    return tuple(permutation), tuple(flips)  # type: ignore
