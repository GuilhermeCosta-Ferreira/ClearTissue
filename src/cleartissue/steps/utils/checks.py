# ================================================================
# 0. Section: IMPORTS
# ================================================================
from ...actors import SampleBatch, ClearVolume


# ================================================================
# 1. Section: CHECKS
# ================================================================
def require_cell_volume(data: SampleBatch) -> None:
    """Cells are a volume on the tissue grid, as every step after regularize needs."""
    if not isinstance(data.cells, ClearVolume):
        raise TypeError("Cells must be a volume: run regularize first")
    if data.tissue.shape != data.cells.shape:
        raise ValueError(
            f"Tissue shape {data.tissue.shape} does not match cells shape "
            f"{data.cells.shape}"
        )
