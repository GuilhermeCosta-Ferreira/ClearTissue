"""Figures of the whole cohort: what was chosen per animal and how well they align.

Uses the cached values of every animal in COHORT, and reads each registered
cord once. Cells are counted as the sum of the cell volume, see plot_cells.py.

Run from the repo root, after prepare_data.py:
    poetry run python scripts/paper/plot_cohort.py
"""

# ================================================================
# 0. Section: IMPORTS
# ================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from dataclasses import dataclass
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter

from cleartissue.adapters.StepDataLoader import StepDataLoader
from cleartissue.domain_model.analysis import spinal_level_bounds
from cleartissue.domain_model.analysis.cord_profile import (
    place_on_atlas,
    summarise_curves,
)

from paper_common import (
    ATLAS_ASPECT,
    ATLAS_COLOR,
    CELL_COLOR,
    CORD_REGIONS,
    COHORT,
    LEVELS,
    MUTED_COLOR,
    REGISTRATION_STEP,
    STEP_LABELS,
    TISSUE_COLOR,
    add_level_axis,
    crop_limits,
    find_step,
    level_slices,
    load_atlas,
    load_project,
    load_recovered,
    load_segments,
    new_panel,
    new_row,
    normalise,
    region_bounds,
    save,
    saved_shape,
    scale_bar,
    show,
    top_view,
    voxel_mm,
)


# ================================================================
# 1. Section: Types
# ================================================================
@dataclass(frozen=True)
class RegisteredCohort:
    """Per-animal summaries in atlas space, in COHORT order."""

    tops: list[NDArray]
    level_images: NDArray  # (animal, level, row, col), each scaled to 0..1
    level_density: NDArray  # (animal, spinal level), cells per mm³
    region_cells: dict[str, NDArray]  # cord region -> mean density section


# ================================================================
# 2. Section: Inputs
# ================================================================
FOLDER: str = "cohort"
SMOOTH_VOXELS: float = 1.5
MIN_COVERAGE: float = 0.5  # part of a level a cord must cover to be counted


# ================================================================
# 3. Section: Functions
# ================================================================
def main() -> None:
    values = {run.mouse: load_recovered(run) for run in COHORT}
    plot_crop_windows()
    plot_rotation_angles(values)
    plot_atlas_coverage(values)
    plot_width_alignment(values)
    plot_dice(values)
    plot_cells_kept(values)
    plot_saved_counts(values)

    cohort = load_registered()
    plot_registered_stack(cohort)
    plot_mean_sections(cohort)
    plot_level_density(cohort)
    plot_mean_cell_sections(cohort)


def plot_crop_windows() -> None:
    fig, ax = new_panel(10, 8)
    for row, run in enumerate(COHORT):
        start, end = crop_limits(run)
        mm = voxel_mm(run)
        length = saved_shape(run, "StretchSample")[0]
        ax.barh(row, length * mm, color="NR_GREY", height=0.6)
        ax.barh(
            row, (end - start) * mm, left=start * mm, color=TISSUE_COLOR, height=0.6
        )
    _animal_axis(ax)
    ax.set_xlabel("Position along the straightened cord (mm)")
    ax.legend(
        [plt.Rectangle((0, 0), 1, 1, color=c) for c in (TISSUE_COLOR, "NR_GREY")],
        ["Kept", "Removed"],
        frameon=False,
        ncols=2,
        loc="lower right",
        bbox_to_anchor=(1, 1),
    )
    save(fig, FOLDER, "crop_windows")


def plot_rotation_angles(values: dict[str, dict[str, NDArray]]) -> None:
    fig = plt.figure(figsize=(6.5, 6.5), layout="constrained")
    ax = fig.add_subplot(projection="polar")
    for animal in values.values():
        ax.plot([0, np.radians(int(animal["angle"]))], [0, 1], color="NR_GREY", lw=1)
        ax.scatter(np.radians(int(animal["angle"])), 1, s=70, color=TISSUE_COLOR, lw=0)
    ax.set_theta_zero_location("N")
    ax.set_yticks([])
    ax.set_ylim(0, 1.1)
    ax.grid(False)
    ax.set_title("Rotation chosen per animal")
    save(fig, FOLDER, "rotation_angles_polar")

    fig, ax = new_panel(7, 8)
    angles = [int(animal["angle"]) for animal in values.values()]
    ax.axvline(0, color="NR_GREY", lw=1)
    ax.hlines(range(len(angles)), 0, angles, color="NR_GREY", lw=2)
    ax.scatter(angles, range(len(angles)), s=60, color=TISSUE_COLOR, zorder=3)
    _animal_axis(ax)
    ax.set_xticks([-180, -90, 0, 90, 180])
    ax.set_xlabel("Rotation (°)")
    save(fig, FOLDER, "rotation_angles")


def plot_atlas_coverage(values: dict[str, dict[str, NDArray]]) -> None:
    """Where each cord sits on the atlas; before 0 there is no atlas to match."""
    n = len(load_atlas(COHORT[0]).data)
    fig, ax = new_panel(10, 8)
    for row, animal in enumerate(values.values()):
        shift, length = int(animal["shift"]), int(animal["n_slices"])
        ax.barh(row, length, left=shift, color=TISSUE_COLOR, height=0.6)
    add_level_axis(ax, n)
    ax.axvline(0, color="black", lw=1.5)
    ax.set_xlim(min(int(a["shift"]) for a in values.values()) - 10, n)
    _animal_axis(ax)
    ax.set_title("Position of each cord on the atlas")
    save(fig, FOLDER, "atlas_coverage")


def plot_width_alignment(values: dict[str, dict[str, NDArray]]) -> None:
    mm = voxel_mm(COHORT[0])
    atlas = next(iter(values.values()))["atlas_horizontal"] * mm
    n = len(atlas)
    for name in ("unmatched", "matched"):
        curves = np.array(
            [
                place_on_atlas(
                    animal["tissue_horizontal"] * mm,
                    int(animal["shift"]) if name == "matched" else 0,
                    n,
                )
                for animal in values.values()
            ]
        )
        curves[curves == 0] = np.nan
        summary = summarise_curves(curves)

        fig, ax = new_panel(10, 4.5)
        ax.plot(curves.T, color="NR_GREY", lw=0.7)
        ax.plot(summary.mean, color=TISSUE_COLOR, lw=2.5, label="Mean of the cords")
        ax.plot(atlas, color=ATLAS_COLOR, lw=2.5, label="Atlas")
        add_level_axis(ax, n)
        ax.set_ylim(0)
        ax.set_ylabel("Width (mm)")
        ax.set_title(f"Cord widths, {name}")
        ax.legend(frameon=False, loc="lower left")
        save(fig, FOLDER, f"widths_{name}")

        fig, ax = new_panel(11, 7)
        picture = ax.imshow(
            curves,
            cmap="Reds",
            aspect="auto",
            vmin=1,
            vmax=np.nanpercentile(curves, 99),
            interpolation="nearest",
        )
        ax.set_facecolor("#E4E5E6")
        add_level_axis(ax, n, lines=False)
        _animal_axis(ax)
        ax.set_title(f"Cord widths, {name}")
        fig.colorbar(picture, ax=ax, label="Width (mm)", pad=0.01)
        save(fig, FOLDER, f"widths_map_{name}")


def plot_dice(values: dict[str, dict[str, NDArray]]) -> None:
    fig, ax = new_panel(9, 8)
    for row, animal in enumerate(values.values()):
        for key, offset, color in (
            ("dice_before", -0.17, MUTED_COLOR),
            ("dice_after", 0.17, TISSUE_COLOR),
        ):
            low, middle, high = np.nanpercentile(animal[key], [25, 50, 75])
            ax.hlines(row + offset, low, high, color=color, lw=3)
            ax.scatter(middle, row + offset, s=45, color=color, zorder=3)
    _animal_axis(ax)
    ax.set_xlim(right=1)
    ax.set_xlabel("Overlap with the atlas per slice (Dice, median and quartiles)")
    ax.legend(
        [
            plt.Line2D([], [], color=c, marker="o", lw=3)
            for c in (MUTED_COLOR, TISSUE_COLOR)
        ],
        ["Centred only", "Registered"],
        frameon=False,
        ncols=2,
        loc="lower right",
        bbox_to_anchor=(1, 1),
    )
    save(fig, FOLDER, "dice")

    fig, ax = new_panel(10, 4.5)
    for key, color, text in (
        ("dice_before", MUTED_COLOR, "Centred only"),
        ("dice_after", TISSUE_COLOR, "Registered"),
    ):
        summary = summarise_curves(np.array([a[key] for a in values.values()]))
        x = np.arange(len(summary.mean))
        low, high = summary.mean - summary.std, summary.mean + summary.std
        ax.fill_between(x, low, high, color=color, alpha=0.2, lw=0)
        ax.plot(x, summary.mean, color=color, lw=2, label=text)
    add_level_axis(ax, len(x))
    ax.set_ylim(0, 1)
    ax.set_ylabel("Overlap (Dice, mean ± SD)")
    ax.legend(frameon=False, loc="lower left")
    save(fig, FOLDER, "dice_along_cord")


def plot_cells_kept(values: dict[str, dict[str, NDArray]]) -> None:
    labels = list(STEP_LABELS.values())
    for key, name, ylabel in (
        ("cell_totals", "sum", "Cells, summed\n(% of detected)"),
        ("cell_voxels", "voxels", "Cell voxels above 0\n(% of detected)"),
    ):
        curves = np.array([100 * a[key] / a["cell_totals"][0] for a in values.values()])
        fig, ax = new_panel(10, 5)
        ax.plot(labels, curves.T, color="NR_GREY", lw=1.2)
        ax.plot(labels, np.median(curves, 0), color=CELL_COLOR, lw=3, marker="o")
        ax.set_ylim(0)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=30)
        ax.set_title("Each animal (grey) and median (red)")
        save(fig, FOLDER, f"cells_kept_{name}")


def plot_saved_counts(values: dict[str, dict[str, NDArray]]) -> None:
    """Total of the saved region CSV against the cells that were detected."""
    fig, ax = new_panel(6.5, 6)
    top = 0.0
    for run in COHORT:
        folder = load_project(run.mouse).source.step_path(
            *find_step(run.mouse, run.pipeline_id, REGISTRATION_STEP)
        )
        table = pd.read_csv(folder / "sc_sample_region_overlap.csv")
        saved = float(table.loc[table["acronym"] == "root", "cell_sum"].iloc[0]) / 1000
        detected = float(values[run.mouse]["cell_totals"][0]) / 1000
        ax.scatter(detected, saved, s=60, color=CELL_COLOR, lw=0, zorder=3)
        # Right angles need no interpolation, so these animals stand apart.
        if int(values[run.mouse]["angle"]) % 90 == 0:
            ax.annotate(
                f"{run.mouse} ({int(values[run.mouse]['angle'])}°)",
                (detected, saved),
                (8, -4),
                textcoords="offset points",
            )
        top = max(top, detected)
    ax.plot([0, top], [0, top], color=MUTED_COLOR, lw=1.5, ls="--")
    ax.text(top, top, "equal", color=MUTED_COLOR, ha="right", va="bottom")
    ax.set_xlabel("Detected cells (thousands)")
    ax.set_ylabel("Cells in the saved region table\n(thousands)")
    ax.set_xlim(0)
    ax.set_ylim(0)
    save(fig, FOLDER, "cells_saved_vs_detected")


def load_registered() -> RegisteredCohort:
    atlas = load_atlas(COHORT[0]).data
    n = len(atlas)
    bounds = spinal_level_bounds(load_segments(), n)
    middle = level_slices(n)
    regions = region_bounds(n)
    mm3 = voxel_mm(COHORT[0]) ** 3
    atlas_voxels = (atlas > 0).sum(axis=(1, 2))

    tops, images = [], []
    density = np.full((len(COHORT), len(bounds)), np.nan)
    sums = {name: np.zeros(atlas.shape[1:]) for name in regions}
    slices = dict.fromkeys(regions, 0)
    for row, run in enumerate(COHORT):
        loader = StepDataLoader(load_project(run.mouse).source)
        step = find_step(run.mouse, run.pipeline_id, REGISTRATION_STEP)
        tissue = loader.load_tissue(*step).data.astype(np.float32)
        cells = loader.load_cells(*step).data
        covered = tissue.any(axis=(1, 2))
        tops.append(top_view(tissue))
        images.append([normalise(tissue[middle[level]]) for level in LEVELS])

        per_slice = np.where(atlas > 0, cells, 0).sum(axis=(1, 2))
        for column, (_, start, end) in enumerate(bounds):
            used = covered[start:end]
            if used.mean() < MIN_COVERAGE:
                continue
            volume = atlas_voxels[start:end][used].sum() * mm3
            density[row, column] = per_slice[start:end][used].sum() / volume
        for name, (start, end) in regions.items():
            sums[name] += cells[start:end][covered[start:end]].sum(axis=0)
            slices[name] += int(covered[start:end].sum())

    sections = {
        name: gaussian_filter(total, SMOOTH_VOXELS) / (slices[name] * mm3)
        for name, total in sums.items()
        if slices[name] >= MIN_COVERAGE * len(COHORT) * np.ptp(regions[name])
    }
    return RegisteredCohort(tops, np.array(images), density, sections)


def plot_registered_stack(cohort: RegisteredCohort) -> None:
    n = cohort.tops[0].shape[1]
    fig, axes = plt.subplots(
        len(COHORT), 1, figsize=(10, 0.95 * len(COHORT)), layout="constrained"
    )
    fig.get_layout_engine().set(h_pad=0.01, hspace=0)
    for ax, run, image in zip(axes, COHORT, cohort.tops):
        show(ax, image, aspect="auto")
        ax.set_ylabel(run.mouse, rotation=0, ha="right", va="center", fontsize=12)
    add_level_axis(axes[-1], n, lines=False)
    save(fig, FOLDER, "registered_all_animals")


def plot_mean_sections(cohort: RegisteredCohort) -> None:
    """Averages only cords present at a level, so short cords do not dim it."""
    atlas = load_atlas(COHORT[0])
    middle = level_slices(len(atlas.data))
    present = cohort.level_images.any(axis=(2, 3))
    fig, axes = new_row(len(LEVELS), rows=3, size=2.8, aspect=ATLAS_ASPECT)
    for column, level in enumerate(LEVELS):
        images = cohort.level_images[present[:, column], column]
        rows = (
            (images.mean(axis=0), "gray", 1.0),
            (images.std(axis=0), "gray", 0.5),
            (normalise(atlas.tissue_template[middle[level]]), "gray", 1.0),
        )
        for ax, (image, cmap, top) in zip(axes[:, column], rows):
            show(ax, image, cmap=cmap, vmin=0, vmax=top)
        axes[0, column].set_title(f"{level} (n = {len(images)})", fontsize=14)
    for ax, text in zip(axes[:, 0], ("Mean", "SD", "Template")):
        ax.set_ylabel(text)
    scale_bar(axes[-1, -1], 1, voxel_mm(COHORT[0]))
    save(fig, FOLDER, "mean_registered_sections")


def plot_level_density(cohort: RegisteredCohort) -> None:
    n = len(load_atlas(COHORT[0]).data)
    names = [name for name, _, _ in spinal_level_bounds(load_segments(), n)]
    fig, ax = new_panel(12, 8)
    picture = ax.imshow(
        cohort.level_density,
        cmap="Reds",
        aspect="auto",
        vmin=0,
        vmax=np.nanpercentile(cohort.level_density, 98),
        interpolation="nearest",
    )
    ax.set_facecolor("#E4E5E6")  # level not covered by this cord
    ax.set_xticks(range(len(names)), names, fontsize=10)
    _animal_axis(ax)
    ax.tick_params(length=0)
    fig.colorbar(picture, ax=ax, label="Cells per mm³", pad=0.01)
    save(fig, FOLDER, "cells_level_by_animal")


def plot_mean_cell_sections(cohort: RegisteredCohort) -> None:
    atlas = load_atlas(COHORT[0]).data
    bounds = region_bounds(len(atlas))
    top = max(float(np.percentile(m, 99.8)) for m in cohort.region_cells.values())
    fig, axes = new_row(len(cohort.region_cells), size=3.8, aspect=ATLAS_ASPECT)
    for ax, (region, density) in zip(axes[0], cohort.region_cells.items()):
        picture = ax.imshow(density, cmap="Reds", vmin=0, vmax=top)
        middle = sum(bounds[region]) // 2
        ax.contour(atlas[middle] > 0, levels=[0.5], colors=["black"], linewidths=1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.set_title(CORD_REGIONS[region])
    fig.colorbar(picture, ax=axes, label="Cells per mm³", shrink=0.8)
    save(fig, FOLDER, "cells_mean_sections")


# ──────────────────────────────────────────────────────
# 3.1 Subsection: Helper Functions
# ──────────────────────────────────────────────────────
def _animal_axis(ax) -> None:
    ax.set_yticks(range(len(COHORT)), [run.mouse for run in COHORT], fontsize=12)
    ax.set_ylim(len(COHORT) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)


if __name__ == "__main__":
    main()
