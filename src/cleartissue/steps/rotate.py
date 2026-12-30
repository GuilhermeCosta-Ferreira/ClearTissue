# ================================================================
# 0. Section: IMPORTS
# ================================================================
import numpy as np
import matplotlib.pyplot as plt

from numpy.typing import NDArray
from scipy.ndimage import rotate
from matplotlib.backend_bases import Event, MouseEvent
from pypeline import Step, StepRegistry
from dataclasses import dataclass, replace

from ..actors import SampleBatch, ClearVolume


# ================================================================
# 1. Section: STEP
# ================================================================
@StepRegistry.register("rotate")
@dataclass
class Rotate(Step[SampleBatch, SampleBatch]):
    def run(self, data: SampleBatch) -> SampleBatch:
        tilt = pca_tilt(data.tissue.data > 0, data.atlas.data > 0)
        angle = choose_flip(data.tissue.data, data.atlas.tissue_template, tilt)

        # Never blend the cells: blending smears one cell over 3 or 4 voxels
        tissue = rotate_slices(data.tissue.data, angle, order=1)
        cells = rotate_slices(data.cells.data, angle, order=0)
        return replace(
            data,
            tissue=replace(data.tissue, data=tissue),
            cells=replace(data.cells, data=cells),
        )

    def validate_input(self, data: SampleBatch) -> None:
        if not isinstance(data.cells, ClearVolume):
            raise TypeError("Cells must be a volume: run regularize first")
        if data.tissue.shape != data.cells.shape:
            raise ValueError(
                f"Tissue shape {data.tissue.shape} does not match cells shape "
                f"{data.cells.shape}"
            )

    def validate_output(self, output: SampleBatch) -> None: ...


# ──────────────────────────────────────────────────────
# 1.1 Subsection: Helper Functions
# ──────────────────────────────────────────────────────
def pca_tilt(tissue: NDArray, atlas: NDArray) -> float:
    return (axis_angle(tissue) - axis_angle(atlas) + 90) % 180 - 90


def axis_angle(masks: NDArray) -> float:
    doubled = 0j
    for mask in masks:
        points = np.argwhere(mask)
        if len(points) < 50:
            continue
        values, vectors = np.linalg.eigh(np.cov(points.T))
        row, col = vectors[:, 1]
        # An axis has no sign (30° is 210°): average doubled angles, then halve
        weight = 1 - values[0] / values[1]  # 0 for a round slice, 1 for a line
        doubled += weight * np.exp(2j * np.arctan2(row, col))
    return float(np.degrees(np.angle(doubled)) / 2)


def choose_flip(tissue: NDArray, template: NDArray, tilt: float) -> float:
    options = (tilt, (tilt + 360) % 360 - 180)
    slice_ = middle(np.nan_to_num(tissue))

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(crop(middle(template)), cmap="gray")
    axes[0].set_title("Atlas")
    for ax, angle in zip(axes[1:], options):
        ax.imshow(crop(rotate(slice_, angle, reshape=False, order=1)), cmap="gray")
        ax.set_title(f"{angle:.1f}°: click if this matches")
    for ax in axes:
        ax.axis("off")

    chosen: list[float] = []

    def on_click(event: Event) -> None:
        if isinstance(event, MouseEvent) and event.inaxes in axes[1:]:
            chosen.append(options[list(axes[1:]).index(event.inaxes)])
            plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", on_click)
    plt.show(block=True)

    if not chosen:
        raise RuntimeError("Window closed without choosing an orientation")
    return chosen[0]


def rotate_slices(volume: NDArray, angle: float, order: int) -> NDArray:
    return rotate(
        volume, angle, axes=(1, 2), reshape=False, order=order, mode="constant"
    )


def crop(image: NDArray, margin: int = 10) -> NDArray:
    # The cord fills a small part of the slice; zoom on it so the flip is visible
    rows, cols = np.nonzero(image > 0)
    if not len(rows):
        return image
    return image[
        max(rows.min() - margin, 0) : rows.max() + margin + 1,
        max(cols.min() - margin, 0) : cols.max() + margin + 1,
    ]


def middle(volume: NDArray, half_width: int = 5) -> NDArray:
    # A few slices around the middle: sharper than the whole cord, steadier than one
    filled = np.flatnonzero(np.count_nonzero(volume, axis=(1, 2)))
    centre = filled[len(filled) // 2]
    return volume[max(centre - half_width, 0) : centre + half_width + 1].mean(axis=0)
