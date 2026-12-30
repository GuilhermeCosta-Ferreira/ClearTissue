"""Validation figures on the ground-truth cord, whose cells were virus-labelled.

They show where the labelled cells land in the atlas and how close they are to
lamina 9, the motor neurons, compared with chance. POOL_LEVELS is where most
of the cells were found, not a target known beforehand.

Cells are counted as the sum of the cell volume, see plot_cells.py.

Run from the repo root, after prepare_data.py:
    poetry run python scripts/paper/plot_ground_truth.py
"""

# ================================================================
# 0. Section: IMPORTS
# ================================================================
import numpy as np

from numpy.typing import NDArray
from matplotlib.axes import Axes
from matplotlib.patches import Circle
from scipy.ndimage import distance_transform_edt

from cleartissue.domain_model.analysis import spinal_level_bounds
from cleartissue.domain_model.transformations.utils.noise import (
    get_biggest_slice,
    get_minimum_circle_params,
)

from paper_common import (
    ATLAS_ASPECT,
    CELL_COLOR,
    GROUND_TRUTH,
    MUTED_COLOR,
    REGISTRATION_STEP,
    add_level_axis,
    image_panel,
    load_atlas,
    load_cells,
    load_segments,
    load_structures,
    load_tissue,
    new_panel,
    new_row,
    save,
    scale_bar,
    show,
    side_view,
    top_view,
    voxel_mm,
)

# ================================================================
# 1. Section: Inputs
# ================================================================
FOLDER: str = "ground_truth"
POOL_LEVELS: tuple[str, ...] = ("L3", "L4")
N_SECTIONS: int = 5
SLAB_HALF: int = 4  # slices either side whose cells are drawn on a section
TOP_REGIONS: int = 12
MIN_WEIGHT: float = 0.2  # hides the faint rim interpolation leaves round a cell


# ================================================================
# 2. Section: Functions
# ================================================================
def main() -> None:
    plot_registered_views()
    plot_sections()
    plot_levels()
    plot_regions()
    plot_motor_pools()
    plot_distance_to_motor_neurons()
    plot_share_in_motor_neurons()
    plot_masked_cells()


def plot_registered_views() -> None:
    tissue, cells = _registered()
    atlas = load_atlas(GROUND_TRUTH)
    motor = np.isin(atlas.data, _motor_labels())
    for name, view in (("top", top_view), ("side", side_view)):
        image = view(tissue)
        for with_atlas in (False, True):
            fig, ax = image_panel(image.shape)
            show(ax, image)
            if with_atlas:
                _outline(ax, view(atlas.data > 0), "white")
                _outline(ax, view(motor), "NR_BLUE")
            _dots(ax, view(cells), size=16)
            add_level_axis(ax, len(cells), lines=False)
            title = "Labelled cells after registration"
            ax.set_title(title + (", lamina 9 in blue" if with_atlas else ""))
            suffix = "_lamina9" if with_atlas else ""
            save(fig, FOLDER, f"registered_cells_{name}{suffix}")


def plot_sections() -> None:
    tissue, cells = _registered()
    atlas = load_atlas(GROUND_TRUTH).data
    start, end = _pool_range()
    # Sections evenly spread over the cells, not over the levels.
    along = np.cumsum(cells[start:end].sum(axis=(1, 2)))
    shares = (np.arange(N_SECTIONS) + 0.5) / N_SECTIONS
    slices = start + np.searchsorted(along, shares * along[-1])

    fig, axes = new_row(N_SECTIONS, size=3.4, rows=2, aspect=ATLAS_ASPECT)
    for column, sl in enumerate(slices):
        show(axes[0, column], tissue[sl])
        show(axes[1, column], np.zeros_like(tissue[sl]), cmap="Greys")
        slab = cells[sl - SLAB_HALF : sl + SLAB_HALF + 1].max(axis=0)
        for row, line in ((0, "white"), (1, "black")):
            ax = axes[row, column]
            _outline(ax, atlas[sl] > 0, line)
            _outline(ax, np.isin(atlas[sl], _motor_labels()), "NR_DARK_BLUE")
            _dots(ax, slab, size=20)
        axes[0, column].set_title(f"{_level_at(int(sl))}, slice {sl}", fontsize=14)
    scale_bar(axes[0, -1], 1, voxel_mm(GROUND_TRUTH))
    scale_bar(axes[1, -1], 1, voxel_mm(GROUND_TRUTH), "black")
    thickness = (2 * SLAB_HALF + 1) * voxel_mm(GROUND_TRUTH) * 1000
    fig.supxlabel(f"Cells within {thickness:.0f} µm, lamina 9 in blue", fontsize=14)
    save(fig, FOLDER, "sections")


def plot_levels() -> None:
    cells = _registered()[1]
    motor = np.isin(load_atlas(GROUND_TRUTH).data, _motor_labels())
    inside = load_atlas(GROUND_TRUTH).data > 0
    bounds = spinal_level_bounds(load_segments(), len(cells))
    in_motor = [(cells * motor)[a:b].sum() for _, a, b in bounds]
    elsewhere = [(cells * (inside & ~motor))[a:b].sum() for _, a, b in bounds]
    names = [name for name, _, _ in bounds]

    fig, ax = new_panel(12, 4.5)
    ax.bar(names, in_motor, color=CELL_COLOR, width=0.75, label="Lamina 9")
    ax.bar(
        names,
        elsewhere,
        bottom=in_motor,
        color="NR_GREY",
        width=0.75,
        label="Elsewhere in the cord",
    )
    ax.set_ylabel("Labelled cells")
    ax.tick_params(axis="x", length=0, labelsize=11)
    ax.margins(x=0.01)
    ax.legend(frameon=False)
    save(fig, FOLDER, "cells_per_level")


def plot_regions() -> None:
    names = {i: s["name"].split("_")[0] for i, s in load_structures().items()}
    totals: dict[str, float] = {}
    for label, count in _cells_per_label(slice(None)).items():
        name = "Lamina 9" if label in _motor_labels() else names[label]
        totals[name] = totals.get(name, 0.0) + count
    _bars(totals, "Labelled cells, whole cord", "cells_per_region", ("Lamina 9",))


def plot_motor_pools() -> None:
    names = {i: s["name"] for i, s in load_structures().items()}
    counts = _cells_per_label(slice(*_pool_range()))
    pools = {
        names[label].split(" moto")[0]: count
        for label, count in counts.items()
        if label in _motor_labels()
    }
    levels = "–".join((POOL_LEVELS[0], POOL_LEVELS[-1]))
    _bars(pools, f"Labelled cells, {levels}", "cells_per_motor_pool", tuple(pools))


def plot_distance_to_motor_neurons() -> None:
    """Cells against every grey-matter voxel of the same slices, i.e. chance."""
    cells = _registered()[1][slice(*_pool_range())]
    atlas = load_atlas(GROUND_TRUTH).data[slice(*_pool_range())]
    um = voxel_mm(GROUND_TRUTH) * 1000
    distance = distance_transform_edt(~np.isin(atlas, _motor_labels())) * um
    grey = np.isin(atlas, _grey_labels())
    # Each slice weighs as much for chance as it does for the cells.
    per_slice = cells.sum(axis=(1, 2)) / np.maximum(grey.sum(axis=(1, 2)), 1)
    chance = grey * per_slice[:, None, None]

    fig, ax = new_panel(7, 5)
    for weights, color, text in (
        (chance, MUTED_COLOR, "Any grey matter voxel"),
        (cells, CELL_COLOR, "Labelled cells"),
    ):
        order = np.argsort(distance[weights > 0])
        share = np.cumsum(weights[weights > 0][order]) / weights.sum()
        ax.plot(
            distance[weights > 0][order], 100 * share, color=color, lw=2.5, label=text
        )
    ax.set_xlim(0, 600)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Distance to lamina 9 (µm)")
    ax.set_ylabel("Share within distance (%)")
    ax.legend(frameon=False, loc="lower right")
    save(fig, FOLDER, "distance_to_lamina9")


def plot_share_in_motor_neurons() -> None:
    cells = _registered()[1][slice(*_pool_range())]
    atlas = load_atlas(GROUND_TRUTH).data[slice(*_pool_range())]
    motor, grey = np.isin(atlas, _motor_labels()), np.isin(atlas, _grey_labels())
    shares = {
        "Labelled\ncells": 100 * float(cells[motor].sum() / cells.sum()),
        "Grey matter\nvolume": 100 * float(motor.sum() / grey.sum()),
    }
    fig, ax = new_panel(4.5, 5)
    bars = ax.bar(
        list(shares), list(shares.values()), color=[CELL_COLOR, MUTED_COLOR], width=0.65
    )
    ax.bar_label(bars, fmt="%.0f%%", padding=3, fontsize=14)
    ax.set_ylabel("Share in lamina 9 (%)")
    ax.tick_params(axis="x", length=0)
    save(fig, FOLDER, "share_in_lamina9")


def plot_masked_cells() -> None:
    """Cells CylindricalMaskSample removed, and the two circles it used.

    The step fits one circle to the tissue and a separate one to the cells. A
    compact cluster gives the cells a small, off-centre circle.
    """
    before = load_cells(GROUND_TRUTH, "RotateSample")
    after = load_cells(GROUND_TRUTH, "CylindricalMaskSample")
    tissue = load_tissue(GROUND_TRUTH, "RotateSample")
    removed = np.where(after == 0, before, 0)

    fig, ax = new_panel(6.5, 6.5)
    show(ax, tissue.max(axis=0))
    ax.set_facecolor("black")
    _dots(ax, after.max(axis=0), size=22, color="NR_GREY", label="Kept")
    _dots(ax, removed.max(axis=0), size=22, label="Removed")
    for volume, color, style in ((tissue, "white", "--"), (before, "NR_BLUE", "-")):
        centre, radius = get_minimum_circle_params(get_biggest_slice(volume))
        ax.add_patch(Circle(centre, radius, fill=False, color=color, ls=style, lw=2))
    (x, y), radius = get_minimum_circle_params(get_biggest_slice(tissue))
    ax.set_xlim(x - radius - 10, x + radius + 10)
    ax.set_ylim(y + radius + 10, y - radius - 10)
    share = 100 * removed.sum() / before.sum()
    ax.set_title(f"The mask removed {share:.0f}% of the cells")
    ax.set_xlabel("Circle fitted to tissue (dashed) and to cells (blue)", fontsize=14)
    ax.legend(loc="lower left", fontsize=12)
    save(fig, FOLDER, "cells_removed_by_mask")


# ──────────────────────────────────────────────────────
# 2.1 Subsection: Helper Functions
# ──────────────────────────────────────────────────────
def _registered() -> tuple[NDArray, NDArray]:
    return (
        load_tissue(GROUND_TRUTH, REGISTRATION_STEP),
        load_cells(GROUND_TRUTH, REGISTRATION_STEP),
    )


def _pool_range() -> tuple[int, int]:
    n = len(load_atlas(GROUND_TRUTH).data)
    bounds = {name: (a, b) for name, a, b in spinal_level_bounds(load_segments(), n)}
    return bounds[POOL_LEVELS[0]][0], bounds[POOL_LEVELS[-1]][1]


def _level_at(sl: int) -> str:
    n = len(load_atlas(GROUND_TRUTH).data)
    bounds = spinal_level_bounds(load_segments(), n)
    return next(name for name, start, end in bounds if start <= sl < end)


def _labels_under(acronym: str) -> list[int]:
    structures = load_structures()
    parent = next(i for i, s in structures.items() if s["acronym"] == acronym)
    return [i for i, s in structures.items() if parent in s["structure_id_path"]]


def _motor_labels() -> list[int]:
    return _labels_under("MN")


def _grey_labels() -> list[int]:
    return _labels_under("GM")


def _cells_per_label(slices: slice) -> dict[int, float]:
    cells = _registered()[1][slices]
    labels = load_atlas(GROUND_TRUTH).data[slices].astype(int)
    counts = np.bincount(labels.ravel(), weights=cells.ravel())
    return {i: float(c) for i, c in enumerate(counts) if i > 0 and c > 0}


def _bars(
    values: dict[str, float], xlabel: str, name: str, highlighted: tuple[str, ...]
) -> None:
    top = sorted(values.items(), key=lambda item: -item[1])[:TOP_REGIONS]
    fig, ax = new_panel(8, 0.42 * len(top) + 1.2)
    bars = ax.barh(
        [label for label, _ in top],
        [count for _, count in top],
        color=[CELL_COLOR if label in highlighted else "NR_GREY" for label, _ in top],
        height=0.7,
    )
    ax.bar_label(bars, fmt="%.0f", padding=4, fontsize=12)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.tick_params(axis="y", length=0, labelsize=12)
    save(fig, FOLDER, name)


def _outline(ax: Axes, mask: NDArray, color: str) -> None:
    if mask.any():
        ax.contour(mask, levels=[0.5], colors=[color], linewidths=1.2)


def _dots(
    ax: Axes,
    image: NDArray,
    size: float,
    color: str = CELL_COLOR,
    label: str | None = None,
) -> None:
    rows, cols = np.nonzero(image > MIN_WEIGHT)
    ax.scatter(cols, rows, s=size, color=color, lw=0, label=label, zorder=3)


if __name__ == "__main__":
    main()
