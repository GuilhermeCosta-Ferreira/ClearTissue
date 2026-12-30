# ================================================================
# 0. Section: IMPORTS
# ================================================================
import numpy as np
import matplotlib.pyplot as plt

from dataclasses import dataclass
from matplotlib.widgets import Slider
from matplotlib.colors import ListedColormap
from pypeline import Step, StepRegistry

from ...actors import SampleBatch, ClearVolume


# ================================================================
# 1. Section: STEP
# ================================================================
@StepRegistry.register("view")
@dataclass
class View(Step[SampleBatch, SampleBatch]):
    def run(self, data: SampleBatch) -> SampleBatch:
        volume = data.tissue.data
        vmax = np.nanpercentile(volume[volume > 0], 99)

        # Cells in red; points (before regularize) have no slices, so none are shown
        cells = (
            np.nan_to_num(data.cells.data)
            if isinstance(data.cells, ClearVolume)
            else np.zeros_like(volume)
        )
        dots = lambda sl: np.ma.masked_less_equal(cells[sl], 0)

        fig, ax = plt.subplots()
        image = ax.imshow(volume[0], cmap="gray", vmin=0, vmax=vmax)
        overlay = ax.imshow(dots(0), cmap=ListedColormap(["red"]), interpolation="none")
        slider_ax = fig.add_axes((0.15, 0.02, 0.7, 0.03))
        slider = Slider(
            slider_ax, "slice", 0, volume.shape[0] - 1, valinit=0, valstep=1
        )

        def show(sl: float) -> None:
            image.set_data(volume[int(sl)])
            overlay.set_data(dots(int(sl)))

        slider.on_changed(show)

        # Blocks the run until the window is closed
        plt.show(block=True)
        return data

    def validate_input(self, data: SampleBatch) -> None: ...

    def validate_output(self, output: SampleBatch) -> None: ...
