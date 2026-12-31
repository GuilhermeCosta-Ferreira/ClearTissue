# ================================================================
# 0. Section: IMPORTS
# ================================================================
import numpy as np
import matplotlib.pyplot as plt

from numpy.typing import NDArray
from dataclasses import dataclass
from matplotlib.widgets import Slider
from pypeline import Step, StepRegistry
from matplotlib.colors import ListedColormap
from matplotlib.collections import LineCollection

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

        fig, ax = plt.subplots()
        image = ax.imshow(volume[0], cmap="gray", vmin=0, vmax=vmax)
        overlay = ax.imshow(dots(0), cmap=ListedColormap(["red"]), interpolation="none")
        # Region borders as lines between pixels, thinner than a pixel; drawn last
        edges = None
        if self.atlas_outline:
            edges = LineCollection(
                outline(data.atlas.data[0]), colors="cyan", linewidths=0.5
            )
            ax.add_collection(edges)
        slider_ax = fig.add_axes((0.15, 0.02, 0.7, 0.03))
        slider = Slider(
            slider_ax, "slice", 0, volume.shape[0] - 1, valinit=0, valstep=1
        )

        def show(sl: float) -> None:
            image.set_data(volume[int(sl)])
            overlay.set_data(dots(int(sl)))
            if edges is not None:
                edges.set_segments(outline(data.atlas.data[int(sl)]))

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
def outline(labels: NDArray) -> list[NDArray]:
    """Pixel edges where the label changes, each a `(2, 2)` segment of `(x, y)` ends."""
    # Label differs from the pixel above: a horizontal edge on top of the pixel
    rows, cols = np.nonzero(labels[1:] != labels[:-1])
    horizontal = [((c - 0.5, r + 0.5), (c + 0.5, r + 0.5)) for r, c in zip(rows, cols)]

    # Label differs from the pixel to the left: a vertical edge on its left side
    rows, cols = np.nonzero(labels[:, 1:] != labels[:, :-1])
    vertical = [((c + 0.5, r - 0.5), (c + 0.5, r + 0.5)) for r, c in zip(rows, cols)]
    return [np.array(segment, dtype=float) for segment in horizontal + vertical]
