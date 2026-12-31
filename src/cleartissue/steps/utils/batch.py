# ================================================================
# 0. Section: IMPORTS
# ================================================================
from numpy.typing import NDArray
from dataclasses import replace

from ...actors import SampleBatch


# ================================================================
# 1. Section: BATCH
# ================================================================
def with_volumes(data: SampleBatch, tissue: NDArray, cells: NDArray) -> SampleBatch:
    # Geometry steps always change both together, so cells stay on the tissue grid
    return replace(
        data,
        tissue=replace(data.tissue, data=tissue),
        cells=replace(data.cells, data=cells),
    )
