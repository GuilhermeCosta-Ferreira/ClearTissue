# ================================================================
# 0. Section: IMPORTS
# ================================================================
import numpy as np
import matplotlib.pyplot as plt

from dataclasses import dataclass
from matplotlib.widgets import Slider
from matplotlib.colors import ListedColormap
from numpy.typing import NDArray
from pypeline import Step, StepRegistry

from ...actors import SampleBatch, ClearVolume


# ================================================================
# 1. Section: STEP
# ================================================================
@StepRegistry.register("view")
@dataclass
class View(Step[SampleBatch, SampleBatch]):
    atlas_outline: bool = False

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
        borders = lambda sl: np.ma.masked_equal(outline(data.atlas.data[sl]), 0)

        fig, ax = plt.subplots()
        image = ax.imshow(volume[0], cmap="gray", vmin=0, vmax=vmax)
        overlay = ax.imshow(dots(0), cmap=ListedColormap(["red"]), interpolation="none")
        # Region borders of the atlas segmentation, drawn last so they sit on top
        edges = None
        if self.atlas_outline:
            edges = ax.imshow(
                borders(0), cmap=ListedColormap(["cyan"]), interpolation="none"
            )
        slider_ax = fig.add_axes((0.15, 0.02, 0.7, 0.03))
        slider = Slider(
            slider_ax, "slice", 0, volume.shape[0] - 1, valinit=0, valstep=1
        )

        def show(sl: float) -> None:
            image.set_data(volume[int(sl)])
            overlay.set_data(dots(int(sl)))
            if edges is not None:
                edges.set_data(borders(int(sl)))

        slider.on_changed(show)

        # Blocks the run until the window is closed
        plt.show(block=True)
        return data

    def validate_input(self, data: SampleBatch) -> None:
        # The outline is drawn voxel for voxel, so both must share one grid
        if self.atlas_outline and data.atlas.shape != data.tissue.shape:
            raise ValueError(
                f"Atlas shape {data.atlas.shape} does not match tissue shape "
                f"{data.tissue.shape}: run register_to_atlas first"
            )

    def validate_output(self, output: SampleBatch) -> None: ...


# ──────────────────────────────────────────────────────
# 1.1 Subsection: Helper Functions
# ──────────────────────────────────────────────────────
def outline(labels: NDArray) -> NDArray:
    """Pixels where the label changes from a neighbour, including the outer border."""
    edge = np.zeros(labels.shape, dtype=bool)
    edge[1:] |= labels[1:] != labels[:-1]
    edge[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    return edge
