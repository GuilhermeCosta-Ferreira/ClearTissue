# ================================================================
# 0. Section: IMPORTS
# ================================================================
import numpy as np
import matplotlib.pyplot as plt

from dataclasses import dataclass
from matplotlib.widgets import Slider
from pypeline import Step, StepRegistry

from ..actors import SampleBatch


# ================================================================
# 1. Section: STEP
# ================================================================
@StepRegistry.register("view")
@dataclass
class View(Step[SampleBatch, SampleBatch]):
    def run(self, data: SampleBatch) -> SampleBatch:
        volume = data.tissue.data
        vmax = np.nanpercentile(volume[volume > 0], 99)

        fig, ax = plt.subplots()
        image = ax.imshow(volume[0], cmap="gray", vmin=0, vmax=vmax)
        slider_ax = fig.add_axes((0.15, 0.02, 0.7, 0.03))
        slider = Slider(
            slider_ax, "slice", 0, volume.shape[0] - 1, valinit=0, valstep=1
        )
        slider.on_changed(lambda sl: image.set_data(volume[int(sl)]))

        # Blocks the run until the window is closed
        plt.show(block=True)
        return data

    def validate_input(self, data: SampleBatch) -> None: ...

    def validate_output(self, output: SampleBatch) -> None: ...
