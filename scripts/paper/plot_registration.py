"""Figures of the atlas registration: finding the shift, then the warped cord.

The pipeline keeps only the final warped volume, so there are no panels for the
affine or B-spline stage on their own.

Run from the repo root, after prepare_data.py:
    poetry run python scripts/paper/plot_registration.py
"""

# ================================================================
# 0. Section: IMPORTS
# ================================================================
import numpy as np
import matplotlib.pyplot as plt

from numpy.typing import NDArray
from matplotlib.axes import Axes
from matplotlib.patches import ConnectionPatch

from cleartissue.domain_model.data import Atlas
from cleartissue.domain_model.transformations.utils.size_match import (
    find_best_shift_by_correlation,
    find_correlation_peaks,
)

from paper_common import (
    ATLAS_ASPECT,
    ATLAS_COLOR,
    MUTED_COLOR,
    REGISTRATION_STEP,
    TISSUE_COLOR,
    STEP_EXAMPLES,
    AnimalRun,
    add_level_axis,
    annotation_rgb,
    centroid,
    example_slices,
    image_panel,
    load_atlas,
    load_recovered,
    load_structures,
    load_tissue,
    new_panel,
    new_row,
    normalise,
    save,
    scale_bar,
    show,
    side_view,
    top_view,
    two_colour,
    voxel_mm,
    window,
)

# ================================================================
# 1. Section: Inputs
# ================================================================
CHECKER_SIZE: int = 16  # voxels
GREY_MATTER_ID: int = 71
MATCH_EVERY: int = 60  # slices between the drawn tissue-atlas links


# ================================================================
# 2. Section: Functions
# ================================================================
def main() -> None:
    for run in STEP_EXAMPLES:
        folder = f"{run.mouse}/04_registration"
        plot_width_profiles(run, folder)
        plot_correlation(run, folder)
        plot_slice_matching(run, folder)
        plot_registered_views(run, folder)
        plot_slice_stages(run, folder)
        plot_overlays(run, folder)
        plot_region_outlines(run, folder)
        plot_dice(run, folder)


def plot_width_profiles(run: AnimalRun, folder: str) -> None:
    values, mm = load_recovered(run), voxel_mm(run)
    shift = int(values["shift"])
    for direction, text in (("horizontal", "Width"), ("vertical", "Height")):
        tissue = values[f"tissue_{direction}"] * mm
        atlas = values[f"atlas_{direction}"] * mm
        for name, offset in (("unmatched", 0), ("matched", shift)):
            fig, ax = new_panel(10, 4)
            ax.plot(atlas, color=ATLAS_COLOR, lw=2, label="Atlas")
            position = np.arange(len(tissue)) + offset
            ax.plot(position, tissue, color=TISSUE_COLOR, lw=1.5, label="Tissue")
            add_level_axis(ax, len(atlas))
            ax.set_ylabel(f"{text} (mm)")
            ax.set_ylim(0)
            ax.set_title(f"Shift of {offset} slices ({offset * mm:.2g} mm)")
            ax.legend(frameon=False, loc="lower left")
            save(fig, folder, f"profile_{text.lower()}_{name}")


def plot_correlation(run: AnimalRun, folder: str) -> None:
    """Score of every shift the size matching can choose from."""
    values, mm = load_recovered(run), voxel_mm(run)
    _, scores = find_best_shift_by_correlation(
        values["tissue_horizontal"], values["atlas_horizontal"]
    )
    peaks = find_correlation_peaks(scores)
    scored = scores[np.isfinite(scores[:, 1])]
    lookup = dict(zip(scored[:, 0].astype(int), scored[:, 1]))
    shift = int(values["shift"])

    fig, ax = new_panel(8, 5)
    ax.plot(scored[:, 0] * mm, scored[:, 1], color=MUTED_COLOR, lw=2)
    ax.scatter(
        peaks * mm,
        [lookup[int(p)] for p in peaks],
        s=60,
        color="white",
        edgecolor=MUTED_COLOR,
        lw=1.5,
        zorder=3,
        label="Peaks offered",
    )
    if shift in lookup:
        ax.scatter(
            shift * mm,
            lookup[shift],
            s=90,
            color=TISSUE_COLOR,
            zorder=4,
            label=f"Shift used ({shift} slices)",
        )
    ax.set_xlabel("Shift along the atlas (mm)")
    ax.set_ylabel("Correlation of the widths (r)")
    ax.set_title("Finding the atlas position")
    ax.legend(frameon=False)
    save(fig, folder, "shift_correlation")


def plot_slice_matching(run: AnimalRun, folder: str) -> None:
    """Tissue above atlas, with lines joining the slices paired by the shift."""
    tissue = top_view(load_tissue(run, "EmptySpaceTrimSample"))
    template = top_view(load_atlas(run).tissue_template)
    shift = int(load_recovered(run)["shift"])
    n = template.shape[1]

    fig, axes = plt.subplots(2, 1, figsize=(13, 5), layout="constrained")
    fig.get_layout_engine().set(hspace=0.25)
    show(axes[0], tissue)
    axes[0].set_xlim(0, n)  # same mm per inch as the atlas below
    axes[0].set_title("Trimmed cord", loc="left")
    show(axes[1], template)
    axes[1].set_xlim(0, n)
    add_level_axis(axes[1], n, lines=False)
    axes[1].set_xlabel("Atlas template", fontweight="bold", fontsize=18, loc="left")
    for sl in range(0, tissue.shape[1], MATCH_EVERY):
        if not 0 <= sl + shift < n:
            continue
        link = ConnectionPatch(
            xyA=(sl, tissue.shape[0] - 1),
            coordsA=axes[0].transData,
            xyB=(sl + shift, 0),
            coordsB=axes[1].transData,
            color="NR_DARK_BLUE",
            lw=1.2,
        )
        fig.add_artist(link)
    save(fig, folder, "slice_matching")


def plot_registered_views(run: AnimalRun, folder: str) -> None:
    atlas, registered = load_atlas(run), load_tissue(run, REGISTRATION_STEP)
    n = len(atlas.data)
    mask = (atlas.data > 0).astype(np.float32)
    for name, view in (("top", top_view), ("side", side_view)):
        image, outline = view(registered), view(mask)
        for with_outline in (False, True):
            fig, ax = image_panel(image.shape)
            show(ax, image)
            if with_outline:
                ax.contour(outline, levels=[0.5], colors=["NR_BLUE"], linewidths=1.5)
            add_level_axis(ax, n, lines=False)
            title = "Registered cord"
            ax.set_title(title + (" and atlas outline" if with_outline else ""))
            save(
                fig,
                folder,
                f"registered_{name}{'_outline' if with_outline else ''}",
            )

    middle = atlas.data.shape[2] // 2
    for name, image in (
        ("tissue", registered[:, :, middle].T),
        ("template", atlas.tissue_template[:, :, middle].T),
        ("annotation", annotation_rgb(atlas.data[:, :, middle].T, 0.0)),
    ):
        fig, ax = image_panel(image.shape)
        show(ax, image)
        add_level_axis(ax, n, lines=False)
        ax.set_title(f"Midline section, {name}")
        save(fig, folder, f"midline_{name}")


def plot_slice_stages(run: AnimalRun, folder: str) -> None:
    """Trimmed, registered, template and annotation for each level."""
    trimmed = load_tissue(run, "EmptySpaceTrimSample")
    registered = load_tissue(run, REGISTRATION_STEP)
    atlas = load_atlas(run)
    shift = int(load_recovered(run)["shift"])
    slices = example_slices(run, len(atlas.data))
    rows = ("Trimmed", "Registered", "Template", "Annotation")

    fig, axes = new_row(len(slices), rows=len(rows), size=2.6, aspect=ATLAS_ASPECT)
    for column, (level, sl) in enumerate(slices.items()):
        target = sl + shift
        images = (
            _on_atlas_canvas(trimmed[sl], atlas.data[target]),
            registered[target],
            atlas.tissue_template[target],
            annotation_rgb(atlas.data[target], 0.0),
        )
        for row, image in enumerate(images):
            show(axes[row, column], image)
        axes[0, column].set_title(level)

        single, panels = new_row(len(rows), size=3.4, aspect=ATLAS_ASPECT)
        for ax, image, title in zip(panels[0], images, rows):
            show(ax, image)
            ax.set_title(title)
        scale_bar(panels[0, -1], 1, voxel_mm(run))
        panels[0, 0].set_ylabel(level)
        save(single, folder, f"stages_{level}")
    for ax, text in zip(axes[:, 0], rows):
        ax.set_ylabel(text)
    scale_bar(axes[-1, -1], 1, voxel_mm(run))
    save(fig, folder, "stages_all_levels")


def plot_overlays(run: AnimalRun, folder: str) -> None:
    trimmed = load_tissue(run, "EmptySpaceTrimSample")
    registered = load_tissue(run, REGISTRATION_STEP)
    atlas = load_atlas(run)
    shift = int(load_recovered(run)["shift"])
    slices = example_slices(run, len(atlas.data))

    fig, axes = new_row(len(slices), rows=2, aspect=ATLAS_ASPECT)
    masks, mask_axes = new_row(len(slices), rows=2, aspect=ATLAS_ASPECT)
    board, checker_axes = new_row(len(slices), aspect=ATLAS_ASPECT)
    for column, (level, sl) in enumerate(slices.items()):
        template = atlas.tissue_template[sl + shift]
        before = _on_atlas_canvas(trimmed[sl], atlas.data[sl + shift])
        after = registered[sl + shift]
        show(axes[0, column], two_colour(before, template))
        show(axes[1, column], two_colour(after, template))
        axes[0, column].set_title(level)
        inside = (atlas.data[sl + shift] > 0).astype(float)
        for row, image in enumerate((before, after)):
            show(mask_axes[row, column], two_colour((image > 0).astype(float), inside))
        mask_axes[0, column].set_title(level)
        show(checker_axes[0, column], _checkerboard(after, template))
        checker_axes[0, column].set_title(level)
    for figure, grid, name in (
        (fig, axes, "overlay_before_after"),
        (masks, mask_axes, "overlay_masks_before_after"),
    ):
        grid[0, 0].set_ylabel("Before")
        grid[1, 0].set_ylabel("Registered")
        scale_bar(grid[1, -1], 1, voxel_mm(run))
        figure.supxlabel("Tissue only red, atlas only blue, both white", fontsize=14)
        save(figure, folder, name)
    scale_bar(checker_axes[0, -1], 1, voxel_mm(run))
    board.supxlabel("Alternating squares of tissue and atlas template", fontsize=14)
    save(board, folder, "overlay_checkerboard")


def plot_region_outlines(run: AnimalRun, folder: str) -> None:
    registered, atlas = load_tissue(run, REGISTRATION_STEP), load_atlas(run)
    shift = int(load_recovered(run)["shift"])
    slices = example_slices(run, len(atlas.data))
    for name, draw in (("regions", _region_lines), ("grey_matter", _grey_matter_line)):
        fig, axes = new_row(len(slices), aspect=ATLAS_ASPECT)
        for ax, (level, sl) in zip(axes[0], slices.items()):
            show(ax, registered[sl + shift])
            draw(ax, atlas, sl + shift)
            ax.set_title(level)
        scale_bar(axes[0, -1], 1, voxel_mm(run))
        save(fig, folder, f"outlines_{name}")


def plot_dice(run: AnimalRun, folder: str) -> None:
    values = load_recovered(run)
    before, after = values["dice_before"], values["dice_after"]
    fig, ax = new_panel(10, 4)
    ax.plot(before, color=MUTED_COLOR, lw=1.5, label="Centred only")
    ax.plot(after, color=TISSUE_COLOR, lw=1.5, label="Registered")
    add_level_axis(ax, len(before))
    ax.set_ylim(0, 1)
    ax.set_ylabel("Overlap with atlas (Dice)")
    ax.legend(frameon=False, loc="lower left")
    save(fig, folder, "dice_along_cord")

    fig, ax = new_panel(4.5, 5)
    groups = [d[np.isfinite(d)] for d in (before, after)]
    parts = ax.violinplot(groups, showextrema=False, widths=0.8)
    for body, color in zip(parts["bodies"], (MUTED_COLOR, TISSUE_COLOR)):
        body.set(facecolor=color, alpha=0.6, linewidth=0)
    medians = [float(np.median(g)) for g in groups]
    ax.scatter([1, 2], medians, s=60, color="black", zorder=3)
    for x, value in zip((1, 2), medians):
        ax.annotate(f"{value:.2f}", (x, value), (12, 0), textcoords="offset points")
    ax.set_xticks([1, 2], ["Centred only", "Registered"])
    ax.set_ylabel("Overlap per slice (Dice)")
    ax.set_ylim(top=1)
    save(fig, folder, "dice_distribution")


# ──────────────────────────────────────────────────────
# 2.1 Subsection: Helper Functions
# ──────────────────────────────────────────────────────
def _on_atlas_canvas(tissue: NDArray, atlas_slice: NDArray) -> NDArray:
    """Tissue slice moved, unscaled, so its centroid sits on the atlas'."""
    height, width = atlas_slice.shape
    row, col = centroid(atlas_slice)
    half = max(height, width)
    square = window(tissue, centroid(tissue), half)
    top, left = half - int(round(row)), half - int(round(col))
    return square[top : top + height, left : left + width]


def _checkerboard(tissue: NDArray, template: NDArray) -> NDArray:
    rows, cols = np.indices(tissue.shape)
    odd = (rows // CHECKER_SIZE + cols // CHECKER_SIZE) % 2 == 1
    return np.where(odd, normalise(tissue), normalise(template))


def _region_lines(ax: Axes, atlas: Atlas, sl: int) -> None:
    labels = atlas.data[sl]
    for label in np.unique(labels[labels > 0]):
        ax.contour(labels == label, levels=[0.5], colors=["NR_BLUE"], linewidths=0.6)


def _grey_matter_line(ax: Axes, atlas: Atlas, sl: int) -> None:
    labels = atlas.data[sl]
    grey = [
        i
        for i, info in load_structures().items()
        if GREY_MATTER_ID in info["structure_id_path"]
    ]
    ax.contour(labels > 0, levels=[0.5], colors=["NR_BLUE"], linewidths=1.5)
    ax.contour(np.isin(labels, grey), levels=[0.5], colors=["NR_BLUE"], linewidths=1.5)


if __name__ == "__main__":
    main()
