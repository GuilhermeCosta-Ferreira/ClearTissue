"""Figures of what goes into the pipeline: cleared tissue, detected cells, atlas.

Run from the repo root, after prepare_data.py:
    poetry run python scripts/paper/plot_inputs.py
"""

# ================================================================
# 0. Section: IMPORTS
# ================================================================
import json

import numpy as np

from numpy.typing import NDArray
from matplotlib.axes import Axes

from cleartissue.adapters.RawDataLoader import RawDataLoader

from paper_common import (
    ATLAS_ASPECT,
    ATLAS_COLOR,
    CELL_COLOR,
    EXAMPLES,
    LEVELS,
    MUTED_COLOR,
    STEP_EXAMPLES,
    AnimalRun,
    add_level_axis,
    annotation_rgb,
    centroid,
    image_panel,
    level_slices,
    load_atlas,
    load_cells,
    load_project,
    load_structures,
    load_tissue,
    load_volume,
    new_panel,
    new_row,
    save,
    scale_bar,
    show,
    side_view,
    top_view,
    voxel_mm,
    window,
)

# ================================================================
# 1. Section: Inputs
# ================================================================
SLICE_FRACTIONS: tuple[float, ...] = (0.05, 0.2, 0.35, 0.5, 0.65, 0.8)
ZOOM_FRACTION: float = 0.35  # position along the cord of the voxel zoom
ZOOM_HALF: int = 14  # voxels
MAX_DOTS: int = 5000  # above this many cells, draw their density instead
AXIS_NAMES: dict[str, str] = {
    "a": "rostral → caudal",
    "p": "caudal → rostral",
    "s": "dorsal → ventral",
    "i": "ventral → dorsal",
    "r": "right → left",
    "l": "left → right",
}


# ================================================================
# 2. Section: Functions
# ================================================================
def main() -> None:
    for run in STEP_EXAMPLES:
        folder = f"{run.mouse}/01_inputs"
        plot_raw_views(run, folder)
        plot_raw_slices(run, folder)
        plot_orientation(run, folder)
        plot_intensity(run, folder)
        plot_cell_density(run, folder)
        plot_cell_rasterisation(run, folder)
    plot_atlas(EXAMPLES[0], "atlas")


def plot_raw_views(run: AnimalRun, folder: str) -> None:
    tissue, cells = load_tissue(run, "OrientSample"), load_cells(run, "OrientSample")
    for name, view, axis in (("top", top_view, 1), ("side", side_view, 2)):
        image = view(tissue)
        fig, ax = image_panel(image.shape)
        show(ax, image)
        scale_bar(ax, 2, voxel_mm(run))
        ax.set_title("Cleared spinal cord")
        save(fig, folder, f"raw_{name}")

        fig, ax = image_panel(image.shape)
        show(ax, image)
        _cell_layer(ax, cells.sum(axis=axis).T)
        scale_bar(ax, 2, voxel_mm(run))
        ax.set_title("Cleared spinal cord and detected cells")
        save(fig, folder, f"raw_{name}_cells")

        fig, ax = image_panel(image.shape)
        show(ax, np.zeros_like(image))
        _cell_layer(ax, cells.sum(axis=axis).T)
        scale_bar(ax, 2, voxel_mm(run))
        ax.set_title("Detected cells")
        save(fig, folder, f"raw_{name}_cells_only")


def plot_raw_slices(run: AnimalRun, folder: str) -> None:
    tissue, cells = load_tissue(run, "OrientSample"), load_cells(run, "OrientSample")
    slices = _slices_at(tissue, SLICE_FRACTIONS)
    for with_cells in (False, True):
        fig, axes = new_row(len(slices))
        for ax, sl in zip(axes[0], slices):
            centre = centroid(tissue[sl])
            show(ax, window(tissue[sl], centre))
            if with_cells:
                _cell_points(ax, window(cells[sl], centre))
            ax.set_title(f"{sl * voxel_mm(run):.1f} mm", fontsize=14)
        scale_bar(axes[0, -1], 1, voxel_mm(run))
        save(fig, folder, "raw_slices_cells" if with_cells else "raw_slices")


def plot_orientation(run: AnimalRun, folder: str) -> None:
    """The three projections of the volume before and after OrientSample."""
    for step, name in (("RegularizeSample", "before"), ("OrientSample", "after")):
        volume = load_volume(run, step)
        fig, axes = new_row(3, size=4.5)
        for axis, ax in enumerate(axes[0]):
            rows, cols = (a for a in range(3) if a != axis)
            show(ax, volume.data.max(axis=axis), aspect="auto")
            ax.set_title(f"Projected along axis {axis}", fontsize=14)
            ax.set_ylabel(AXIS_NAMES[volume.orientation[rows]])
            ax.set_xlabel(AXIS_NAMES[volume.orientation[cols]])
        fig.suptitle(f"Orientation {volume.orientation}", fontweight="bold")
        save(fig, folder, f"orientation_{name}")


def plot_intensity(run: AnimalRun, folder: str) -> None:
    tissue = load_tissue(run, "OrientSample")
    values = tissue[tissue > 0]
    fig, ax = new_panel(6, 5)
    top = float(np.percentile(values, 99.9))
    # Whole-number bin edges: intensities are integers, others leave gaps.
    width = max(1, round(top / 80))
    ax.hist(values, bins=np.arange(0, top + width, width), color=MUTED_COLOR)
    ax.set_yscale("log")
    ax.set_xlabel("Intensity (a.u.)")
    ax.set_ylabel("Voxels")
    ax.set_title("Tissue intensity")
    save(fig, folder, "raw_intensity_histogram")


def plot_cell_density(run: AnimalRun, folder: str) -> None:
    cells = load_cells(run, "OrientSample")
    per_slice = cells.sum(axis=(1, 2))
    position = np.arange(len(per_slice)) * voxel_mm(run)
    fig, ax = new_panel(10, 4)
    ax.fill_between(position, per_slice, color=CELL_COLOR, lw=0)
    ax.set_xlabel("Position along the image (mm)")
    ax.set_ylabel("Cells per slice")
    ax.set_title(f"{int(per_slice.sum()):,} detected cells")
    ax.set_xlim(0, position[-1])
    ax.set_ylim(0)
    save(fig, folder, "raw_cells_per_slice")


def plot_cell_rasterisation(run: AnimalRun, folder: str) -> None:
    """Cell coordinates next to the voxel counts RegularizeSample makes of them."""
    tissue, cells = (
        load_tissue(run, "RegularizeSample"),
        load_cells(run, "RegularizeSample"),
    )
    points = _raw_points(run, voxel_mm(run) * 1000)
    # The raw volume keeps the rostro-caudal axis second.
    sl = int(ZOOM_FRACTION * tissue.shape[1])
    counts = cells[:, sl, :]
    row, col = _densest_spot(counts, ZOOM_HALF)
    box = (col - ZOOM_HALF, col + ZOOM_HALF, row + ZOOM_HALF, row - ZOOM_HALF)

    here = points[np.round(points[:, 1]).astype(int) == sl]
    fig, axes = new_row(2, size=5)
    show(axes[0, 0], tissue[:, sl, :])
    axes[0, 0].scatter(here[:, 2], here[:, 0], s=26, color=CELL_COLOR, lw=0)
    axes[0, 0].set_title("Detected cells (points)")
    show(axes[0, 1], counts, cmap="Reds", vmin=0, vmax=max(counts.max(), 1))
    axes[0, 1].set_title("Cells per 25 µm voxel")
    for ax in axes[0]:
        ax.set_xlim(box[0] - 0.5, box[1] - 0.5)
        ax.set_ylim(box[2] - 0.5, box[3] - 0.5)
    scale_bar(axes[0, 0], 0.2, voxel_mm(run))
    scale_bar(axes[0, 1], 0.2, voxel_mm(run), color="black")
    save(fig, folder, "cells_points_to_voxels")


def plot_atlas(run: AnimalRun, folder: str) -> None:
    atlas = load_atlas(run)
    n = len(atlas.data)
    middle = level_slices(n)

    rows = {
        "template": lambda sl: atlas.tissue_template[sl],
        "annotation": lambda sl: annotation_rgb(atlas.data[sl]),
        "hemispheres": lambda sl: np.where(atlas.data[sl] > 0, atlas.hemisphere[sl], 0),
    }
    for name, picture in rows.items():
        fig, axes = new_row(len(LEVELS), aspect=ATLAS_ASPECT)
        for ax, level in zip(axes[0], LEVELS):
            image = picture(middle[level])
            if name == "hemispheres":
                show(ax, image, cmap="Greys", vmin=0, vmax=3)
            else:
                show(ax, image)
            ax.set_title(level)
        scale_bar(axes[0, -1], 1, voxel_mm(run), "white" if name == "template" else "k")
        save(fig, folder, f"slices_{name}")

    for name, axis in (("top", 1), ("side", 2)):
        image = atlas.tissue_template.max(axis=axis).T
        fig, ax = image_panel(image.shape)
        show(ax, image)
        add_level_axis(ax, n, lines=False)
        ax.set_title("Atlas template")
        save(fig, folder, f"template_{name}")

        image = annotation_rgb(np.take(atlas.data, atlas.data.shape[axis] // 2, axis).T)
        fig, ax = image_panel(image.shape)
        show(ax, image)
        add_level_axis(ax, n, lines=False)
        ax.set_title("Atlas annotation, middle section")
        save(fig, folder, f"annotation_{name}")

    area = (atlas.data > 0).sum(axis=(1, 2)) * voxel_mm(run) ** 2
    grey_ids = [i for i, s in load_structures().items() if 71 in s["structure_id_path"]]
    grey = np.isin(atlas.data, grey_ids).sum(axis=(1, 2)) * voxel_mm(run) ** 2
    fig, ax = new_panel(10, 4)
    ax.plot(area, color=MUTED_COLOR, lw=2, label="Whole section")
    ax.plot(grey, color=ATLAS_COLOR, lw=2, label="Grey matter")
    add_level_axis(ax, n)
    ax.set_ylabel("Area (mm²)")
    ax.set_ylim(0)
    ax.set_title("Atlas cross-section")
    ax.legend(frameon=False)
    save(fig, folder, "area_profile")


# ──────────────────────────────────────────────────────
# 2.1 Subsection: Helper Functions
# ──────────────────────────────────────────────────────
def _slices_at(volume: NDArray, fractions: tuple[float, ...]) -> list[int]:
    filled = np.flatnonzero(volume.any(axis=(1, 2)))
    return [int(filled[int(f * (len(filled) - 1))]) for f in fractions]


def _cell_layer(ax: Axes, per_pixel: NDArray) -> None:
    """Dots for a few cells, a density map where dots would merge."""
    if per_pixel.sum() < MAX_DOTS:
        rows, cols = np.nonzero(per_pixel > 0)
        ax.scatter(cols, rows, s=14, color=CELL_COLOR, lw=0)
        return
    top = float(np.percentile(per_pixel[per_pixel > 0], 99))
    ax.imshow(per_pixel, cmap="nr_red_transparent", vmin=0, vmax=top)


def _cell_points(ax: Axes, image: NDArray) -> None:
    rows, cols = np.nonzero(image > 0)
    ax.scatter(cols, rows, s=5, color=CELL_COLOR, lw=0)


def _raw_points(run: AnimalRun, voxel_um: float) -> NDArray:
    source = load_project(run.mouse).source
    meta = json.loads(source.metadata_path.read_text())
    points = RawDataLoader(source).load_raw_cells(
        tuple(meta["cells_resolution"]),
        tuple(meta["cells_unit"]),
        meta["cells_orientation"],
    )
    return points.data * np.asarray(points.resolution) / voxel_um


def _densest_spot(counts: NDArray, half: int) -> tuple[int, int]:
    """Centre of the window holding the most cells, away from the border."""
    integral = np.pad(counts, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    size = 2 * half
    total = (
        integral[size:, size:]
        - integral[:-size, size:]
        - integral[size:, :-size]
        + integral[:-size, :-size]
    )
    row, col = np.unravel_index(int(np.argmax(total)), total.shape)
    return int(row) + half, int(col) + half


if __name__ == "__main__":
    main()
