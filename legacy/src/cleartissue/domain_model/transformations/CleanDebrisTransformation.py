# ================================================================
# 0. Section: IMPORTS
# ================================================================
import numpy as np

from typing import cast
from scipy.ndimage import label
from dataclasses import dataclass

from ..data import SampleBatch
from .AbstractTransformations import AbstractTransformation

# 8-connectivity inside one axial slice
_SLICE_CONNECTIVITY = np.ones((3, 3), dtype=int)


# ================================================================
# 1. Section: Functions
# ================================================================
@dataclass
class CleanDebrisTransformation(AbstractTransformation):
    def apply(self, batch: SampleBatch) -> SampleBatch:
        # 1. Builds a mask of the tissue
        masked_data = np.where(batch.tissue.data > 0, 1, 0)
        mask = batch.tissue.copy_with(data=masked_data)

        # 2. Per axial slice, keep only the biggest connected component
        kept = np.zeros_like(mask.data)
        for sl in range(mask.data.shape[0]):
            kept[sl] = largest_component_2d(mask.data[sl])

        largest_component = mask.copy_with(data=kept)

        # 3. Restore original intensities inside the kept component
        cleaned_data = np.where(largest_component.data > 0, batch.tissue.data, 0)
        cleaned_tissue = batch.tissue.copy_with(data=cleaned_data)

        return batch.copy_with(tissue=cleaned_tissue)


# ──────────────────────────────────────────────────────
# 1.1 Subsection: Helper Functions
# ──────────────────────────────────────────────────────
def largest_component_2d(slice_mask: np.ndarray) -> np.ndarray:
    labels, nr_components = label_slice(slice_mask)

    if nr_components == 0:
        return slice_mask

    # Component 0 is the background, so ignore it when counting pixels
    component_sizes = np.bincount(labels.ravel())
    component_sizes[0] = 0
    largest_label = int(np.argmax(component_sizes))

    return np.where(labels == largest_label, 1, 0)

def label_slice(slice_mask: np.ndarray) -> tuple[np.ndarray, int]:
    # scipy's stubs type label() as int | tuple, but without output= it is always the tuple
    labels, nr_components = cast(
        tuple[np.ndarray, int], label(slice_mask, structure=_SLICE_CONNECTIVITY)
    )
    return labels, nr_components
