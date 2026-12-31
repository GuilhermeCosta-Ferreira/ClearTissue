# ================================================================
# 0. Section: IMPORTS
# ================================================================
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.axes import Axes
from numpy.typing import NDArray
from dataclasses import dataclass
from cleartissue.types import Layer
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
        tissue = data.tissue.data
        vmax = np.nanpercentile(tissue[tissue > 0], 99)
        fig, ax = plt.subplots()

        # 1. Each layer draws slice 0 and returns how to redraw another slice
        layers = [
            image_layer(ax, tissue, cmap="gray", vmin=0, vmax=vmax),
            image_layer(ax, cells_mask(data), cmap=ListedColormap(["red"])),
        ]
        if self.atlas_outline:
            layers.append(outline_layer(ax, data.atlas.data))

        # 2. The slider redraws every layer at the chosen slice
        def show(sl: float) -> None:
            for layer in layers:
                layer(int(sl))

        slider_ax = fig.add_axes((0.15, 0.02, 0.7, 0.03))
        slider = Slider(slider_ax, "slice", 0, len(tissue) - 1, valinit=0, valstep=1)
        slider.on_changed(show)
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
# 1.1 Subsection: Layers
# ──────────────────────────────────────────────────────
def image_layer(ax: Axes, volume: NDArray, **style) -> Layer:
    image = ax.imshow(volume[0], interpolation="none", **style)
    return lambda sl: image.set_data(volume[sl])


def outline_layer(ax: Axes, labels: NDArray) -> Layer:
    # Lines between pixels, drawn last, so borders stay thinner than a pixel
    edges = LineCollection(outline(labels[0]), colors="cyan", linewidths=0.5)
    ax.add_collection(edges)
    return lambda sl: edges.set_segments(outline(labels[sl]))


# ──────────────────────────────────────────────────────
# 1.2 Subsection: Helper Functions
# ──────────────────────────────────────────────────────
def cells_mask(data: SampleBatch) -> NDArray:
    # Points (before regularize) have no slices, so no cells are shown
    if isinstance(data.cells, ClearVolume):
        return np.ma.masked_less_equal(np.nan_to_num(data.cells.data), 0)
    return np.ma.masked_all(data.tissue.shape)


def outline(labels: NDArray) -> list[NDArray]:
    # Each segment is the pixel edge between two labels, as its (x, y) ends
    rows, cols = np.nonzero(labels[1:] != labels[:-1])
    horizontal = np.stack(
        [np.c_[cols - 0.5, rows + 0.5], np.c_[cols + 0.5, rows + 0.5]], 1
    )
    rows, cols = np.nonzero(labels[:, 1:] != labels[:, :-1])
    vertical = np.stack(
        [np.c_[cols + 0.5, rows - 0.5], np.c_[cols + 0.5, rows + 0.5]], 1
    )
    return list(np.concatenate([horizontal, vertical]))
