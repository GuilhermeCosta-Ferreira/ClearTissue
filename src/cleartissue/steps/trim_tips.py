# ================================================================
# 0. Section: IMPORTS
# ================================================================
from pypeline import Step, StepRegistry
from dataclasses import dataclass, replace

from ..actors import SampleBatch, ClearVolume


# ================================================================
# 1. Section: STEP
# ================================================================
@StepRegistry.register("trim_tips")
@dataclass
class TrimTips(Step[SampleBatch, SampleBatch]):
    start_slice: int
    end_slice: int

    def run(self, data: SampleBatch) -> SampleBatch:
        # Same crop for both so cells stay on the tissue grid; atlas untouched
        keep = slice(self.start_slice, self.end_slice)
        return replace(
            data,
            tissue=replace(data.tissue, data=data.tissue.data[keep]),
            cells=replace(data.cells, data=data.cells.data[keep]),
        )

    def validate_input(self, data: SampleBatch) -> None:
        if not isinstance(data.cells, ClearVolume):
            raise TypeError("Cells must be a volume: run regularize first")
        n = data.tissue.shape[0]
        if not 0 <= self.start_slice < self.end_slice <= n:
            raise ValueError(
                f"Need 0 <= start_slice < end_slice <= {n}, "
                f"got {self.start_slice} and {self.end_slice}"
            )

    def validate_output(self, output: SampleBatch) -> None: ...
