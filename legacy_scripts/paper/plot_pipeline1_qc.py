"""Figures of pipeline 1: straighten the cord, check it, choose where to crop.

Pipeline 1 runs Regularize, Orient and Straighten. Its output is inspected by
eye to pick start_slice and end_slice, which pipeline 2 then uses.

Run from the repo root, after prepare_data.py:
    poetry run python scripts/paper/plot_pipeline1_qc.py
"""

# ================================================================
# 0. Section: IMPORTS
# ================================================================
import numpy as np
import matplotlib.pyplot as plt

from numpy.typing import NDArray
from matplotlib.axes import Axes
from scipy.ndimage import label

from cleartissue.domain_model.data import SpinalCenterline
from cleartissue.domain_model.transformations.utils import get_centerline
from cleartissue.domain_model.analysis.cord_profile import elongation_profile

from paper_common import (
    MUTED_COLOR,
    TISSUE_COLOR,
    STEP_EXAMPLES,
    AnimalRun,
    crop_limits,
    image_panel,
    load_project,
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
PLANE_EVERY: int = 40  # slices between the drawn cutting planes
PLANE_HALF: int = 70  # half-length of a drawn plane, voxels
CROP_OFFSETS: tuple[int, ...] = (-40, -20, 0, 20, 40)  # slices around each cut
VIEW_HALF: int = 110  # rows kept around the straightened cord
MIN_PIECE_VOXELS: int = 10  # smaller specks are not counted as pieces
LINE_COLOR: str = "NR_BLUE"


# ================================================================
# 2. Section: Functions
# ================================================================
def main() -> None:
    for run in STEP_EXAMPLES:
        folder = f"{run.mouse}/02_pipeline1_qc"
        centreline = get_centerline(load_volume(run, "OrientSample"))
        plot_centreline(run, centreline, folder)
        plot_centreline_3d(run, centreline, folder)
        plot_bending(run, centreline, folder)
        plot_straightening(run, folder)
        plot_crop_views(run, folder)
        plot_crop_profiles(run, folder)
        plot_crop_slices(run, folder)


def plot_centreline(run: AnimalRun, centreline: SpinalCenterline, folder: str) -> None:
    tissue = load_tissue(run, "OrientSample")
    centre = centreline.data
    direction = _directions(run, centreline)
    # Column of the centreline that is the image row in each view.
    for name, view, row_axis in (("top", top_view, 2), ("side", side_view, 1)):
        image = view(tissue)
        for planes in (False, True):
            fig, ax = image_panel(image.shape)
            show(ax, image)
            if planes:
                _draw_planes(ax, centre, direction, row_axis)
            ax.plot(centre[:, 0], centre[:, row_axis], color=TISSUE_COLOR, lw=2)
            ax.set_xlim(0, image.shape[1])
            ax.set_ylim(image.shape[0], 0)
            scale_bar(ax, 2, voxel_mm(run))
            title = "Centreline and cutting planes" if planes else "Centreline"
            ax.set_title(title)
            save(fig, folder, f"centreline_{'planes_' if planes else ''}{name}")


def plot_centreline_3d(
    run: AnimalRun, centreline: SpinalCenterline, folder: str
) -> None:
    centre = centreline.data * voxel_mm(run)
    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(projection="3d")
    points = ax.scatter(
        centre[:, 0], centre[:, 2], centre[:, 1], c=centre[:, 0], cmap="Reds_r", s=6
    )
    points.set_clim(0, centre[-1, 0] * 1.4)  # keep the caudal end visible
    ax.set_box_aspect(np.ptp(centre, axis=0)[[0, 2, 1]] + 1.0)
    ax.set_xlabel("Rostro-caudal (mm)", labelpad=25)
    ax.set_ylabel("Left-right (mm)", labelpad=25)
    ax.set_yticks([0, 5, 10])
    ax.set_zticks([])  # under 2 mm deep; its labels would hit the y ones
    ax.set_title("Centreline")
    save(fig, folder, "centreline_3d")


def plot_bending(run: AnimalRun, centreline: SpinalCenterline, folder: str) -> None:
    direction = _directions(run, centreline)
    angle = np.degrees(np.arccos(np.clip(np.abs(direction[:, 0]), 0, 1)))
    position = np.arange(len(angle)) * voxel_mm(run)
    fig, ax = new_panel(10, 4)
    ax.plot(position, angle, color=TISSUE_COLOR, lw=2)
    ax.set_xlabel("Position along the image (mm)")
    ax.set_ylabel("Angle to image axis (°)")
    ax.set_title("Bending corrected by the straightening")
    ax.set_xlim(0, position[-1])
    ax.set_ylim(0)
    save(fig, folder, "bending_angle")


def plot_straightening(run: AnimalRun, folder: str) -> None:
    before, after = load_tissue(run, "OrientSample"), load_tissue(run, "StretchSample")
    for name, view in (("top", top_view), ("side", side_view)):
        images = view(before), view(after)
        height = images[0].shape[0] / images[0].shape[1] * 13
        fig, axes = plt.subplots(
            2, 1, figsize=(13, 2 * height + 1.2), layout="constrained"
        )
        for ax, image, title in zip(axes, images, ("As imaged", "Straightened")):
            show(ax, image)
            ax.set_title(title)
        scale_bar(axes[1], 2, voxel_mm(run))
        save(fig, folder, f"straighten_before_after_{name}")

    fig, ax = new_panel(10, 4)
    position = np.arange(len(before)) * voxel_mm(run)
    middle = (np.array(before.shape[1:]) - 1) / 2
    for volume, color, text in (
        (before, MUTED_COLOR, "As imaged"),
        (after, TISSUE_COLOR, "Straightened"),
    ):
        offset = np.linalg.norm(_centroids(volume) - middle, axis=1) * voxel_mm(run)
        ax.plot(position, offset, color=color, lw=2, label=text)
    ax.set_xlabel("Position along the image (mm)")
    ax.set_ylabel("Distance to image centre (mm)")
    ax.set_title("Cord position in each slice")
    ax.set_xlim(0, position[-1])
    ax.set_ylim(0)
    ax.legend(frameon=False)
    save(fig, folder, "straighten_centre_offset")


def plot_crop_views(run: AnimalRun, folder: str) -> None:
    tissue = load_tissue(run, "StretchSample")
    start, end = crop_limits(run)
    for name, view in (("top", top_view), ("side", side_view)):
        image = view(tissue)
        middle = image.shape[0] // 2
        image = image[max(0, middle - VIEW_HALF) : middle + VIEW_HALF]

        fig, ax = image_panel(image.shape)
        show(ax, image)
        scale_bar(ax, 2, voxel_mm(run))
        ax.set_title("Straightened cord")
        save(fig, folder, f"straightened_{name}")

        fig, ax = image_panel(image.shape)
        show(ax, image)
        for a, b in ((0, start), (end, image.shape[1])):
            ax.axvspan(a - 0.5, b - 0.5, color="black", alpha=0.6, lw=0)
        for cut in (start, end):
            ax.axvline(cut, color=LINE_COLOR, lw=2.5)
        ax.set_xlim(-0.5, image.shape[1] - 0.5)
        ax.set_xticks([start, end], [f"slice {start}", f"slice {end}"])
        ax.tick_params(axis="x", length=0)
        ax.set_title("Crop chosen by eye")
        save(fig, folder, f"crop_{name}")

        fig, ax = image_panel(image[:, start:end].shape)
        show(ax, image[:, start:end])
        scale_bar(ax, 2, voxel_mm(run))
        ax.set_title("Cropped cord")
        save(fig, folder, f"cropped_{name}")


def plot_crop_profiles(run: AnimalRun, folder: str) -> None:
    """Per-slice measures that show why the ends are cut off."""
    tissue = load_tissue(run, "StretchSample")
    mm = voxel_mm(run)
    area = np.count_nonzero(tissue, axis=(1, 2))
    total = tissue.sum(axis=(1, 2))
    profiles = {
        "area": (area * mm**2, "Tissue area (mm²)"),
        "width": (elongation_profile(tissue, "horizontal") * mm, "Width (mm)"),
        "intensity": (
            np.divide(total, area, out=np.full(len(area), np.nan), where=area > 0),
            "Mean intensity (a.u.)",
        ),
        "pieces": (_count_pieces(tissue), "Separate pieces"),
    }
    for name, (values, ylabel) in profiles.items():
        fig, ax = new_panel(10, 4)
        ax.plot(np.arange(len(values)), values, color=TISSUE_COLOR, lw=1.5)
        _shade_crop(ax, run, len(values))
        ax.set_xlabel("Slice")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0)
        save(fig, folder, f"crop_profile_{name}")

    fig, axes = plt.subplots(
        len(profiles), 1, figsize=(10, 11), sharex=True, layout="constrained"
    )
    for ax, (values, ylabel) in zip(axes, profiles.values()):
        ax.plot(np.arange(len(values)), values, color=TISSUE_COLOR, lw=1.5)
        _shade_crop(ax, run, len(values))
        ax.set_ylabel(ylabel.replace(" (", "\n("))
        ax.set_ylim(0)
    axes[-1].set_xlabel("Slice")
    fig.align_ylabels(axes)
    save(fig, folder, "crop_profile_all")


def plot_crop_slices(run: AnimalRun, folder: str) -> None:
    tissue = load_tissue(run, "StretchSample")
    start, end = crop_limits(run)
    centre = ((tissue.shape[1] - 1) / 2, (tissue.shape[2] - 1) / 2)
    for name, cut, inside in (("start", start, 1), ("end", end, -1)):
        fig, axes = new_row(len(CROP_OFFSETS))
        for ax, offset in zip(axes[0], CROP_OFFSETS):
            sl = int(np.clip(cut + offset, 0, len(tissue) - 1))
            show(ax, window(tissue[sl], centre))
            kept = start <= sl < end
            ax.set_title(f"slice {sl}\n{'kept' if kept else 'removed'}", fontsize=14)
        scale_bar(axes[0, -1], 1, voxel_mm(run))
        save(fig, folder, f"crop_slices_{name}")


# ──────────────────────────────────────────────────────
# 2.1 Subsection: Helper Functions
# ──────────────────────────────────────────────────────
def _directions(run: AnimalRun, centreline: SpinalCenterline) -> NDArray:
    config = load_project(run.mouse).io.load_pipeline_config(run.pipeline_id)
    smoothing = config.step_params("StretchSample")["smooth_window_size"]
    direction = centreline.smooth_derivative(smoothing)
    return direction / np.linalg.norm(direction, axis=1, keepdims=True)


def _draw_planes(ax: Axes, centre: NDArray, direction: NDArray, row_axis: int) -> None:
    for sl in range(PLANE_EVERY // 2, len(centre), PLANE_EVERY):
        along, across = direction[sl, 0], direction[sl, row_axis]
        length = np.hypot(along, across)
        step = np.array([-across, along]) / length * PLANE_HALF
        x, y = centre[sl, 0], centre[sl, row_axis]
        ax.plot(
            [x - step[0], x + step[0]],
            [y - step[1], y + step[1]],
            color=LINE_COLOR,
            lw=1.5,
        )


def _centroids(volume: NDArray) -> NDArray:
    out = np.full((len(volume), 2), np.nan)
    for sl, image in enumerate(volume):
        rows, cols = np.nonzero(image)
        if len(rows):
            out[sl] = rows.mean(), cols.mean()
    return out


def _count_pieces(volume: NDArray) -> NDArray:
    pieces = np.zeros(len(volume))
    for sl, image in enumerate(volume):
        labels, _ = label(image > 0)
        pieces[sl] = np.sum(np.bincount(labels.ravel())[1:] >= MIN_PIECE_VOXELS)
    return pieces


def _shade_crop(ax: Axes, run: AnimalRun, n_slices: int) -> None:
    start, end = crop_limits(run)
    for a, b in ((0, start), (end, n_slices)):
        ax.axvspan(a, b, color="NR_GREY", alpha=0.5, lw=0)
    for cut in (start, end):
        ax.axvline(cut, color="NR_DARK_BLUE", lw=2)
    ax.set_xlim(0, n_slices)


if __name__ == "__main__":
    main()
