"""Figures of the detected cells: kept through the steps, then per level and region.

Cells are counted as the SUM of the cell volume, not as its occupied voxels.
RotateSample interpolates the cell volume, which spreads one cell over several
voxels: the sum stays the same but the number of voxels above 0 goes up about
three times. The region CSVs written by cli/analyse.py count those voxels, so
their numbers are higher than the ones drawn here.

Run from the repo root, after prepare_data.py:
    poetry run python scripts/paper/plot_cells.py
"""

# ================================================================
# 0. Section: IMPORTS
# ================================================================
import numpy as np
import matplotlib.pyplot as plt

from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from cleartissue.domain_model.analysis import spinal_level_bounds

from paper_common import (
    ATLAS_ASPECT,
    CELL_COLOR,
    CORD_REGIONS,
    EXAMPLES,
    LEVELS,
    MUTED_COLOR,
    REGISTRATION_STEP,
    STEP_LABELS,
    AnimalRun,
    add_level_axis,
    image_panel,
    level_slices,
    load_atlas,
    load_cells,
    load_recovered,
    load_segments,
    load_structures,
    load_tissue,
    new_panel,
    new_row,
    region_bounds,
    save,
    scale_bar,
    show,
    voxel_mm,
)

# ================================================================
# 1. Section: Inputs
# ================================================================
SLAB_HALF: int = 5  # slices either side whose cells are drawn on a section
SMOOTH_SLICES: float = 6.0
SMOOTH_VOXELS: float = 1.5
TOP_REGIONS: int = 20
ZOOM_HALF: int = 12  # voxels, for the interpolation close-up
GROUP_COLORS: dict[str, str] = {
    "Dorsal horn": "NR_RED",
    "Ventral horn": "NR_DARK_BLUE",
    "Central": MUTED_COLOR,
    "White matter": "NR_GREY",
}
_GROUP_IDS: dict[str, str] = {
    "DH": "Dorsal horn",
    "VH": "Ventral horn",
    "C": "Central",
    "WM": "White matter",
}


# ================================================================
# 2. Section: Functions
# ================================================================
def main() -> None:
    for run in EXAMPLES:
        folder = f"{run.mouse}/05_cells"
        plot_counts_per_step(run, folder)
        plot_interpolation(run, folder)
        plot_projections(run, folder)
        plot_along_cord(run, folder)
        plot_sections(run, folder)
        plot_section_density(run, folder)
        plot_levels(run, folder)
        plot_regions(run, folder)
        plot_region_level_map(run, folder)


def plot_counts_per_step(run: AnimalRun, folder: str) -> None:
    values = load_recovered(run)
    labels = list(STEP_LABELS.values())
    fig, ax = new_panel(10, 5)
    for key, color, text in (
        ("cell_voxels", MUTED_COLOR, "Voxels above 0"),
        ("cell_totals", CELL_COLOR, "Sum of the volume"),
    ):
        counts = values[key] / 1000
        ax.plot(labels, counts, color=color, lw=2, marker="o", ms=8, label=text)
    ax.set_ylim(0)
    ax.set_ylabel("Cells (thousands)")
    ax.tick_params(axis="x", rotation=30)
    ax.legend(frameon=False, loc="upper left")
    save(fig, folder, "cells_per_step")

    kept = 100 * values["cell_totals"] / values["cell_totals"][0]
    fig, ax = new_panel(9, 5)
    bars = ax.barh(labels, kept, color=CELL_COLOR, height=0.65)
    ax.bar_label(bars, fmt="%.0f%%", padding=4, fontsize=12)
    ax.invert_yaxis()
    ax.set_xlim(0, 110)
    ax.set_xlabel("Cells relative to the first step (%)")
    ax.tick_params(axis="y", length=0)
    save(fig, folder, "cells_kept_per_step")


def plot_interpolation(run: AnimalRun, folder: str) -> None:
    """Close-up of the same slice of the cell volume around RotateSample."""
    before, after = load_cells(run, "UntwistSample"), load_cells(run, "RotateSample")
    sl = int(np.argmax(before.sum(axis=(1, 2))))
    fig, axes = new_row(2, size=4.5)
    for ax, volume, title in (
        (axes[0, 0], before, "Before rotation"),
        (axes[0, 1], after, "After rotation"),
    ):
        image = volume[sl]
        rows, cols = np.nonzero(image > 0)
        row, col = int(np.median(rows)), int(np.median(cols))
        crop = image[
            row - ZOOM_HALF : row + ZOOM_HALF, col - ZOOM_HALF : col + ZOOM_HALF
        ]
        picture = ax.imshow(crop, cmap="Reds", vmin=0, vmax=2, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(True)
        ax.set_title(title)
        occupied, total = np.count_nonzero(image > 0), image.sum()
        ax.set_xlabel(f"{occupied:,} voxels above 0\nsum {total:,.0f}")
    fig.colorbar(picture, ax=axes, label="Cells per voxel", shrink=0.7)
    save(fig, folder, "cells_rotation_interpolation")


def plot_projections(run: AnimalRun, folder: str) -> None:
    cells, atlas = load_cells(run, REGISTRATION_STEP), load_atlas(run)
    tissue = load_tissue(run, REGISTRATION_STEP)
    mask = (atlas.data > 0).astype(float)
    n = len(cells)
    for name, axis in (("top", 1), ("side", 2)):
        density = gaussian_filter(cells.sum(axis=axis).T, SMOOTH_VOXELS)
        outline = mask.max(axis=axis).T

        fig, ax = image_panel(density.shape, width=14)
        picture = ax.imshow(
            density, cmap="Reds", vmin=0, vmax=np.percentile(density, 99.5)
        )
        ax.contour(outline, levels=[0.5], colors=["black"], linewidths=1)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        add_level_axis(ax, n, lines=False)
        ax.set_title("Cell density in atlas space")
        fig.colorbar(picture, ax=ax, label="Cells", pad=0.01)
        save(fig, folder, f"cells_density_{name}")

        fig, ax = image_panel(density.shape)
        show(ax, tissue.max(axis=axis).T)
        ax.imshow(
            density,
            cmap="nr_red_transparent",
            vmin=0,
            vmax=np.percentile(density, 99.5),
        )
        add_level_axis(ax, n, lines=False)
        ax.set_title("Registered cord and cell density")
        save(fig, folder, f"cells_density_on_tissue_{name}")


def plot_along_cord(run: AnimalRun, folder: str) -> None:
    cells, atlas = load_cells(run, REGISTRATION_STEP), load_atlas(run)
    inside = np.where(atlas.data > 0, cells, 0)
    n = len(cells)

    fig, ax = new_panel(10, 4)
    ax.fill_between(np.arange(n), inside.sum(axis=(1, 2)), color=CELL_COLOR, lw=0)
    add_level_axis(ax, n)
    ax.set_ylim(0)
    ax.set_ylabel("Cells per slice")
    save(fig, folder, "cells_along_cord")

    fig, ax = new_panel(10, 4)
    for side, color, text in ((1, CELL_COLOR, "Left"), (2, "NR_DARK_BLUE", "Right")):
        half = np.where(atlas.hemisphere == side, inside, 0).sum(axis=(1, 2))
        smooth = gaussian_filter1d(half, SMOOTH_SLICES)
        ax.plot(smooth, color=color, lw=2, label=text)
    add_level_axis(ax, n)
    ax.set_ylim(0)
    ax.set_ylabel("Cells per slice")
    ax.legend(frameon=False)
    save(fig, folder, "cells_along_cord_left_right")


def plot_sections(run: AnimalRun, folder: str) -> None:
    cells, atlas = load_cells(run, REGISTRATION_STEP), load_atlas(run)
    tissue = load_tissue(run, REGISTRATION_STEP)
    middle = level_slices(len(cells))
    for name in ("tissue", "atlas"):
        fig, axes = new_row(len(LEVELS), aspect=ATLAS_ASPECT)
        for ax, level in zip(axes[0], LEVELS):
            sl = middle[level]
            dark = name == "tissue"
            image = tissue[sl] if dark else np.zeros_like(tissue[sl])
            show(ax, image, cmap="gray" if dark else "Greys")
            slab = cells[max(0, sl - SLAB_HALF) : sl + SLAB_HALF + 1].sum(axis=0)
            # Interpolated cells are faint and wide: 0.5 keeps their centres.
            rows, cols = np.nonzero(slab >= 0.5)
            ax.scatter(cols, rows, s=3, color=CELL_COLOR, lw=0)
            line = "NR_BLUE" if dark else "black"
            _outline(ax, atlas.data[sl], line)
            ax.set_title(level)
        scale_bar(axes[0, -1], 1, voxel_mm(run), "white" if name == "tissue" else "k")
        thickness = (2 * SLAB_HALF + 1) * voxel_mm(run) * 1000
        fig.supxlabel(f"Cells within {thickness:.0f} µm", fontsize=14)
        save(fig, folder, f"sections_cells_on_{name}")


def plot_section_density(run: AnimalRun, folder: str) -> None:
    """Mean cell density of a cross-section in each part of the cord."""
    cells, atlas = load_cells(run, REGISTRATION_STEP), load_atlas(run)
    covered = load_tissue(run, REGISTRATION_STEP).any(axis=(1, 2))
    maps, outlines = {}, {}
    for region, (start, end) in region_bounds(len(cells)).items():
        used = np.flatnonzero(covered[start:end]) + start
        if len(used) < (end - start) / 2:
            continue  # mostly beyond the end of this cord
        volume_mm3 = len(used) * voxel_mm(run) ** 3
        maps[region] = gaussian_filter(cells[used].sum(0), SMOOTH_VOXELS) / volume_mm3
        outlines[region] = atlas.data[(start + end) // 2]
    top = max(float(np.percentile(m, 99.8)) for m in maps.values())

    fig, axes = new_row(len(maps), size=3.8, aspect=ATLAS_ASPECT)
    for ax, (region, density) in zip(axes[0], maps.items()):
        picture = ax.imshow(density, cmap="Reds", vmin=0, vmax=top)
        _outline(ax, outlines[region], "black")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.set_title(CORD_REGIONS[region])
    fig.colorbar(picture, ax=axes, label="Cells per mm³", shrink=0.8)
    save(fig, folder, "sections_mean_density")


def plot_levels(run: AnimalRun, folder: str) -> None:
    counts, volumes = _level_region_table(run)
    names = [name for name, _, _ in spinal_level_bounds(load_segments(), 1000)]
    totals, sizes = counts.sum(axis=0), volumes.sum(axis=0)
    density = np.divide(totals, sizes, out=np.zeros(len(totals)), where=sizes > 0)
    for name, values, ylabel in (
        ("count", totals, "Cells"),
        ("density", density, "Cells per mm³"),
    ):
        fig, ax = new_panel(12, 4.5)
        ax.bar(names, values, color=CELL_COLOR, width=0.75)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", length=0, labelsize=11)
        ax.margins(x=0.01)
        save(fig, folder, f"levels_{name}")


def plot_regions(run: AnimalRun, folder: str) -> None:
    counts, volumes = _level_region_table(run)
    regions = _regions()
    totals, sizes = counts.sum(axis=1), volumes.sum(axis=1)
    density = np.divide(totals, sizes, out=np.zeros(len(totals)), where=sizes > 0)
    for name, values, xlabel in (
        ("count", totals, "Cells"),
        ("density", density, "Cells per mm³"),
    ):
        order = np.argsort(values)[::-1][:TOP_REGIONS]
        fig, ax = new_panel(9, 8)
        ax.barh(
            [regions[i][1] for i in order],
            values[order],
            color=[GROUP_COLORS[regions[i][2]] for i in order],
            height=0.7,
        )
        handles = [
            plt.Rectangle((0, 0), 1, 1, color=color) for color in GROUP_COLORS.values()
        ]
        ax.legend(handles, list(GROUP_COLORS), frameon=False, loc="lower right")
        ax.invert_yaxis()
        ax.set_xlabel(xlabel)
        ax.tick_params(axis="y", length=0, labelsize=12)
        save(fig, folder, f"regions_{name}")

    groups = {
        group: sum(totals[i] for i, r in enumerate(regions) if r[2] == group)
        for group in GROUP_COLORS
    }
    fig, ax = new_panel(6, 4.5)
    bars = ax.bar(
        [group.replace(" ", "\n") for group in groups],
        list(groups.values()),
        color=list(GROUP_COLORS.values()),
        width=0.7,
    )
    ax.bar_label(bars, fmt="{:,.0f}", padding=3, fontsize=12)
    ax.set_ylabel("Cells")
    ax.tick_params(axis="x", length=0)
    save(fig, folder, "regions_groups")


def plot_region_level_map(run: AnimalRun, folder: str) -> None:
    counts, volumes = _level_region_table(run)
    density = np.full(counts.shape, np.nan)
    np.divide(counts, volumes, out=density, where=volumes > 0)
    names = [name for name, _, _ in spinal_level_bounds(load_segments(), 1000)]
    regions = _regions()

    fig, ax = new_panel(13, 9)
    picture = ax.imshow(
        density,
        cmap="Reds",
        aspect="auto",
        vmin=0,
        vmax=np.nanpercentile(density, 98),
        interpolation="nearest",
    )
    ax.set_facecolor("#E4E5E6")  # region absent at that level
    ax.set_xticks(range(len(names)), names, fontsize=10)
    ax.set_yticks(range(len(regions)), [r[1] for r in regions], fontsize=10)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    fig.colorbar(picture, ax=ax, label="Cells per mm³", pad=0.01)
    save(fig, folder, "regions_by_level")


# ──────────────────────────────────────────────────────
# 2.1 Subsection: Helper Functions
# ──────────────────────────────────────────────────────
def _outline(ax, labels: NDArray, color: str) -> None:
    grey = [
        i for i, s in load_structures().items() if 71 in s["structure_id_path"]
    ]  # 71 is the grey matter
    for mask in (labels > 0, np.isin(labels, grey)):
        if mask.any():
            ax.contour(mask, levels=[0.5], colors=[color], linewidths=1)


def _regions() -> list[tuple[int, str, str]]:
    """(id, name, group) of the laminae and tracts, motor nuclei pooled."""
    structures = load_structures()
    by_acronym = {info["acronym"]: label for label, info in structures.items()}
    groups = {by_acronym[acronym]: name for acronym, name in _GROUP_IDS.items()}
    found: dict[int, tuple[int, str, str]] = {}
    for info in structures.values():
        path = info["structure_id_path"]
        group = next((groups[i] for i in path if i in groups), None)
        if group is None or (len(path) < 4 and info["acronym"] != "vf"):
            continue
        label = path[min(3, len(path) - 1)]
        # Some atlas names end in the acronym of the lamina they sit in.
        name = structures[label]["name"].split("_")[0]
        found[label] = (label, name, group)
    order = list(GROUP_COLORS)
    return sorted(found.values(), key=lambda r: (order.index(r[2]), r[0]))


def _level_region_table(run: AnimalRun) -> tuple[NDArray, NDArray]:
    """Cells and atlas volume (mm³) as (region, spinal level) arrays.

    Atlas slices beyond the ends of this cord are left out of the volume.
    """
    cells, atlas = load_cells(run, REGISTRATION_STEP), load_atlas(run)
    regions = _regions()
    row_of = {label: row for row, (label, _, _) in enumerate(regions)}
    structures = load_structures()
    lut = np.full(max(int(atlas.data.max()), max(structures)) + 1, -1)
    for label, info in structures.items():
        lut[label] = next(
            (row_of[i] for i in info["structure_id_path"] if i in row_of), -1
        )

    covered = load_tissue(run, REGISTRATION_STEP).any(axis=(1, 2))
    bounds = spinal_level_bounds(load_segments(), len(atlas.data))
    counts = np.zeros((len(regions), len(bounds)))
    voxels = np.zeros_like(counts)
    for column, (_, start, end) in enumerate(bounds):
        rows = lut[atlas.data[start:end].astype(int)]
        known = (rows >= 0) & covered[start:end, None, None]
        counts[:, column] = np.bincount(
            rows[known], weights=cells[start:end][known], minlength=len(regions)
        )
        voxels[:, column] = np.bincount(rows[known], minlength=len(regions))
    return counts, voxels * voxel_mm(run) ** 3


if __name__ == "__main__":
    main()
