# ================================================================
# 0. Section: IMPORTS
# ================================================================
import numpy as np
import matplotlib.pyplot as plt

from numpy.typing import NDArray
from pypeline import Step, StepRegistry
from matplotlib.widgets import RangeSlider
from dataclasses import dataclass, replace

from ..actors import SampleBatch
from .utils import require_cell_volume


# ================================================================
# 1. Section: STEP
# ================================================================
@StepRegistry.register("trim_tips")
@dataclass
class TrimTips(Step[SampleBatch, SampleBatch]):
    start_slice: int | None = None
    end_slice: int | None = None

    def run(self, data: SampleBatch) -> SampleBatch:
        # 1. Missing ends are chosen in a window
        start, end = self.start_slice, self.end_slice
        if start is None or end is None:
            start, end = choose_range(data.tissue.data, start, end)
            print(f"Trim tips: start_slice {start}, end_slice {end}")
        check_range(start, end, data.tissue.shape[0])

        # 2. Same crop for both so cells stay on the tissue grid; atlas untouched
        keep = slice(start, end)
        return replace(
            data,
            tissue=replace(data.tissue, data=data.tissue.data[keep]),
            cells=replace(data.cells, data=data.cells.data[keep]),
        )

    def validate_input(self, data: SampleBatch) -> None:
        require_cell_volume(data)
        if self.start_slice is not None and self.end_slice is not None:
            check_range(self.start_slice, self.end_slice, data.tissue.shape[0])

    def validate_output(self, output: SampleBatch) -> None: ...


# ──────────────────────────────────────────────────────
# 1.1 Subsection: Helper Functions
# ──────────────────────────────────────────────────────
def check_range(start: int, end: int, n: int) -> None:
    if not 0 <= start < end <= n:
        raise ValueError(
            f"Need 0 <= start_slice < end_slice <= {n}, got {start} and {end}"
        )


def choose_range(
    volume: NDArray, start: int | None, end: int | None
) -> tuple[int, int]:
    n = volume.shape[0]
    chosen = [start or 0, end or n]
    vmax = np.nanpercentile(volume[volume > 0], 99)
    # Top and front side views on the left, first and last kept cut on the right
    fig, axes = plt.subplot_mosaic("TTF;SSL", figsize=(14, 6))
    axes["T"].set_title("Set the first and last slice to keep, then close")

    # 1. Two side views with the slices along x, with a red line at each end
    lines = []
    for name, axis in (("T", 1), ("S", 2)):
        side = np.nanmax(volume, axis=axis).T
        axes[name].imshow(side, cmap="gray", aspect="auto", vmin=0, vmax=vmax)
        lines += [axes[name].axvline(x, color="red") for x in chosen]
        axes[name].set_xlim(-0.5, n - 0.5)

    # 2. The axial cut at each end: the first and the last slice that are kept
    cuts = [
        axes[name].imshow(volume[0], cmap="gray", vmin=0, vmax=vmax) for name in "FL"
    ]
    for name in "FL":
        axes[name].axis("off")

    def update(values: tuple[float, float]) -> None:
        chosen[:] = [int(v) for v in values]
        for i, line in enumerate(lines):
            line.set_xdata([chosen[i % 2]] * 2)
        ends = (("F", "first", chosen[0]), ("L", "last", chosen[1] - 1))
        for (name, label, sl), cut in zip(ends, cuts):
            sl = min(max(sl, 0), n - 1)
            cut.set_data(volume[sl])
            axes[name].set_title(f"{label} kept slice: {sl}")
        fig.canvas.draw_idle()

    # 3. The range shown when the window closes is the one used
    slider_ax = fig.add_axes((0.15, 0.01, 0.7, 0.03))
    slider = RangeSlider(
        slider_ax, "slices", 0, n, valinit=(chosen[0], chosen[1]), valstep=1
    )
    slider.on_changed(update)
    update((chosen[0], chosen[1]))
    plt.show(block=True)
    return chosen[0], chosen[1]
