# ================================================================
# 0. Section: IMPORTS
# ================================================================
import numpy as np

from typing import cast
from scipy.ndimage import label
from pypeline import Step, StepRegistry
from dataclasses import dataclass, replace

from ..actors import SampleBatch


# ================================================================
# 1. Section: STEP
# ================================================================
@StepRegistry.register("clean_debris")
@dataclass
class CleanDebris(Step[SampleBatch, SampleBatch]):
    def run(self, data: SampleBatch) -> SampleBatch:
        # 1. Builds a mask of the tissue
        masked_data = np.where(data.tissue.data > 0, 1, 0)
        mask = replace(data.tissue, data=masked_data)

        # 2. Per axial slice, keep only the biggest connected component
        kept = np.zeros_like(mask.data)
        for sl in range(mask.data.shape[0]):
            kept[sl] = largest_component_2d(mask.data[sl])

        largest_component = replace(mask, data=kept)

        # 3. Restore original intensities inside the kept component
        cleaned_data = np.where(largest_component.data > 0, data.tissue.data, 0)
        cleaned_tissue = replace(data.tissue, data=cleaned_data)

        return replace(data, tissue=cleaned_tissue)

    def validate_input(self, data: SampleBatch) -> None:
        ...

    def validate_output(self, output: SampleBatch) -> None: ...


# ──────────────────────────────────────────────────────
# 1.1 Subsection: Helper Functions
# ──────────────────────────────────────────────────────
def largest_component_2d(slice_mask: np.ndarray) -> np.ndarray:
    labels, nr_components = cast(tuple[np.ndarray, int], label(slice_mask))

    if nr_components == 0:
        return slice_mask

    # Component 0 is the background, so ignore it when counting pixels
    component_sizes = np.bincount(labels.ravel())
    component_sizes[0] = 0
    largest_label = int(np.argmax(component_sizes))

    return np.where(labels == largest_label, 1, 0)
