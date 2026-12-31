"""Figures of pipeline 2: what each step does to the cord, up to registration.

Everything is drawn from the volumes saved after each step, plus the values
prepare_data.py recovered from them.

Run from the repo root, after prepare_data.py:
    poetry run python scripts/paper/plot_pipeline2_steps.py
"""

# ================================================================
# 0. Section: IMPORTS
# ================================================================
import numpy as np
import matplotlib.pyplot as plt

from dataclasses import dataclass
from numpy.typing import NDArray
from matplotlib.patches import Circle, Rectangle

from cleartissue.domain_model.analysis import pc1_angle_along_axis
from cleartissue.domain_model.transformations.utils.noise import get_biggest_slice

from paper_common import (
    MUTED_COLOR,
    REGISTRATION_STEP,
    STEP_LABELS,
    TISSUE_COLOR,
    STEP_EXAMPLES,
    AnimalRun,
    annotation_rgb,
    centroid,
    crop_limits,
    example_slices,
    image_panel,
    load_atlas,
    load_project,
    load_recovered,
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
# 1. Section: Types
# ================================================================
@dataclass(frozen=True)
class StepSummary:
    top: NDArray
    side: NDArray
    slices: dict[str, NDArray]  # level -> cross-section
    size: int  # voxels in the saved volume


# ================================================================
# 2. Section: Inputs
# ================================================================
ANGLE_BINS: int = 180  # angular resolution of the outline maps
VIEW_HALF: int = 75  # rows kept around the cord in the step montages
UNTWIST_LEVEL: str = "L3"  # slice used to explain the untwist
FAR_SLICES: int = 250  # distance between the two overlaid slices


# ================================================================
# 3. Section: Functions
# ================================================================
def main() -> None:
    for run in STEP_EXAMPLES:
        folder = f"{run.mouse}/03_pipeline2_steps"
        steps = summarise_steps(run)
        plot_step_views(run, steps, folder)
        plot_step_slices(run, steps, folder)
        plot_volume_sizes(steps, folder)
        plot_untwist_transform(run, folder)
        plot_untwist_outline(run, folder)
        plot_untwist_slices(run, folder)
        plot_rotation(run, folder)
        plot_mask(run, folder)
        plot_trim(run, folder)


def summarise_steps(run: AnimalRun) -> dict[str, StepSummary]:
    """One pass over every saved step, since each volume is slow to read."""
    slices = example_slices(run, len(load_atlas(run).data))
    start, _ = crop_limits(run)
    offsets = dict.fromkeys(
        ("RegularizeSample", "OrientSample", "StretchSample"), start
    )
    offsets[REGISTRATION_STEP] = int(load_recovered(run)["shift"])

    summaries = {}
    for step in STEP_LABELS:
        tissue = load_tissue(run, step)
        pictures = {}
        # Regularize still has the raw axis order, so its axis 0 is not the cord.
        if step != "RegularizeSample":
            for level, sl in slices.items():
                image = tissue[sl + offsets.get(step, 0)]
                pictures[level] = window(image, centroid(image))
        summaries[step] = StepSummary(
            top_view(tissue), side_view(tissue), pictures, tissue.size
        )
    return summaries


def plot_step_views(run: AnimalRun, steps: dict[str, StepSummary], folder: str) -> None:
    """Both projections after every step, one by one and stacked."""
    for name in ("top", "side"):
        images = {}
        for step, summary in steps.items():
            if step == "RegularizeSample":
                continue  # same tissue as Orient, only the axes differ
            image = summary.top if name == "top" else summary.side
            images[step] = image if step == "OrientSample" else _middle_rows(image)

        for number, (step, image) in enumerate(images.items(), start=1):
            fig, ax = image_panel(image.shape)
            show(ax, image)
            scale_bar(ax, 2, voxel_mm(run))
            ax.set_title(STEP_LABELS[step])
            save(fig, folder, f"step{number}_{_slug(step)}_{name}")

        # Same mm per inch in every row, so lengths compare down the stack.
        longest = max(image.shape[1] for image in images.values())
        heights = [image.shape[0] for image in images.values()]
        fig, axes = plt.subplots(
            len(images),
            1,
            figsize=(13, 13 * sum(heights) / longest + 0.45 * len(images)),
            height_ratios=heights,
            layout="constrained",
        )
        for ax, (step, image) in zip(axes, images.items()):
            canvas = np.zeros((image.shape[0], longest), dtype=np.float32)
            canvas[:, : image.shape[1]] = normalise(image)
            show(ax, canvas)
            ax.set_title(STEP_LABELS[step], loc="left", fontsize=14)
        scale_bar(axes[-1], 2, voxel_mm(run))
        save(fig, folder, f"all_steps_{name}")


def plot_step_slices(
    run: AnimalRun, steps: dict[str, StepSummary], folder: str
) -> None:
    """The same cross-sections followed through every step."""
    drawn = {step: s.slices for step, s in steps.items() if s.slices}
    levels = list(next(iter(drawn.values())))
    fig, axes = new_row(len(levels), size=2.4, rows=len(drawn))
    for row, (step, pictures) in zip(axes, drawn.items()):
        for ax, image in zip(row, pictures.values()):
            show(ax, image)
        row[0].set_ylabel(STEP_LABELS[step], fontsize=14)
    for ax, level in zip(axes[0], levels):
        ax.set_title(level)
    scale_bar(axes[-1, -1], 1, voxel_mm(run))
    save(fig, folder, "all_steps_slices")


def plot_volume_sizes(steps: dict[str, StepSummary], folder: str) -> None:
    fig, ax = new_panel(9, 5)
    bars = ax.barh(
        [STEP_LABELS[step] for step in steps],
        [summary.size / 1e6 for summary in steps.values()],
        color=MUTED_COLOR,
        height=0.65,
    )
    ax.bar_label(bars, fmt="%.0f", padding=4, fontsize=12)
    ax.invert_yaxis()
    ax.set_xlabel("Volume size (million voxels)")
    ax.tick_params(axis="y", length=0)
    save(fig, folder, "volume_size_per_step")


def plot_untwist_transform(run: AnimalRun, folder: str) -> None:
    """Angles are counter-clockwise on screen, like the RotateSample angle."""
    values = load_recovered(run)
    mm = voxel_mm(run)
    position = np.arange(len(values["untwist_angle"])) * mm

    fig, ax = new_panel(10, 4)
    ax.axhline(0, color="NR_GREY", lw=1)
    ax.plot(position, values["untwist_angle"], color=TISSUE_COLOR, lw=2)
    ax.set_xlabel("Position along the cord (mm)")
    ax.set_ylabel("Rotation (°)")
    ax.set_title("Rotation applied to each slice")
    ax.set_xlim(0, position[-1])
    save(fig, folder, "untwist_angle")

    moved_um = _content_shift(values) * mm * 1000
    fig, ax = new_panel(10, 4)
    ax.axhline(0, color="NR_GREY", lw=1)
    for column, color, text in (
        (0, TISSUE_COLOR, "Across the image"),
        (1, "NR_DARK_BLUE", "Down the image"),
    ):
        ax.plot(position, moved_um[:, column], color=color, lw=1.5, label=text)
    ax.set_xlabel("Position along the cord (mm)")
    ax.set_ylabel("Translation (µm)")
    ax.set_title("Translation applied to each slice")
    ax.set_xlim(0, position[-1])
    ax.legend(frameon=False)
    save(fig, folder, "untwist_translation")

    before = pc1_angle_along_axis(load_tissue(run, "StartEndTransformtaion"), 0)
    after = pc1_angle_along_axis(load_tissue(run, "UntwistSample"), 0)
    fig, ax = new_panel(10, 4)
    for angle, color, text in (
        (before, MUTED_COLOR, "Before"),
        (after, TISSUE_COLOR, "After untwist"),
    ):
        # Points, not a line: the angle wraps from +90 to -90 degrees.
        ax.scatter(position, angle, s=5, color=color, lw=0, label=text)
    ax.set_xlabel("Position along the cord (mm)")
    ax.set_ylabel("Long-axis angle (°)")
    ax.set_yticks([-90, -45, 0, 45, 90])
    ax.set_title("Orientation of each slice")
    ax.set_xlim(0, position[-1])
    ax.legend(frameon=False, markerscale=4)
    save(fig, folder, "untwist_long_axis_angle")


def plot_untwist_outline(run: AnimalRun, folder: str) -> None:
    """Cord outline unrolled: slanted bands are twist, flat bands are none."""
    images = {
        "before": _outline_map(load_tissue(run, "StartEndTransformtaion")),
        "after": _outline_map(load_tissue(run, "UntwistSample")),
    }
    extent = (0, len(images["before"]) * voxel_mm(run), 360, 0)
    for name, image in images.items():
        fig, ax = new_panel(11, 4)
        picture = ax.imshow(
            image.T,
            cmap="gray",
            aspect="auto",
            extent=extent,
            vmin=0.7,
            vmax=1.3,
            interpolation="nearest",
        )
        ax.set_yticks([0, 90, 180, 270, 360])
        ax.set_xlabel("Position along the cord (mm)")
        ax.set_ylabel("Direction (°)")
        ax.set_title(f"Cord outline {name} untwist")
        fig.colorbar(picture, ax=ax, label="Radius / slice mean", pad=0.01)
        save(fig, folder, f"untwist_outline_{name}")


def plot_untwist_slices(run: AnimalRun, folder: str) -> None:
    sl = example_slices(run, len(load_atlas(run).data))[UNTWIST_LEVEL]
    config = load_project(run.mouse).io.load_pipeline_config(run.pipeline_id)
    size = int(config.step_params("UntwistSample")["window_size"])

    untwisted = load_tissue(run, "UntwistSample")
    reference = untwisted[max(0, sl - size) : sl].mean(axis=0)
    after = untwisted[sl]
    before = load_tissue(run, "StartEndTransformtaion")[sl]
    centre = centroid(reference > 0.05 * reference.max())
    panels = {
        f"Mean of previous {size} slices": window(reference, centre),
        "Slice before": window(before, centre),
        "Slice after": window(after, centre),
    }
    fig, axes = new_row(5, size=3.4)
    for ax, (title, image) in zip(axes[0], panels.items()):
        show(ax, image)
        ax.set_title(title, fontsize=14)
    fixed = panels[f"Mean of previous {size} slices"]
    for ax, title in zip(axes[0, 3:], ("Slice before", "Slice after")):
        show(ax, two_colour(panels[title], fixed))
        ax.set_title(f"{title} on reference", fontsize=14)
    scale_bar(axes[0, -1], 1, voxel_mm(run))
    save(fig, folder, "untwist_one_slice")

    # A slice far away shows the accumulated twist, a neighbour would not.
    fig, axes = new_row(2, size=4)
    far = max(0, sl - FAR_SLICES)
    for ax, step, title in (
        (axes[0, 0], "StartEndTransformtaion", "Before untwist"),
        (axes[0, 1], "UntwistSample", "After untwist"),
    ):
        tissue = load_tissue(run, step)
        pair = window(tissue[sl], centre), window(tissue[far], centre)
        show(ax, two_colour(*pair))
        ax.set_title(title)
    scale_bar(axes[0, 1], 1, voxel_mm(run))
    distance = (sl - far) * voxel_mm(run)
    fig.supxlabel(f"Two slices {distance:.1f} mm apart (red and blue)", fontsize=14)
    save(fig, folder, "untwist_distant_slices")

    fig, axes = new_row(2, size=4)
    for ax, step, title in (
        (axes[0, 0], "StartEndTransformtaion", "Before untwist"),
        (axes[0, 1], "UntwistSample", "After untwist"),
    ):
        mean = load_tissue(run, step).mean(axis=0)
        show(ax, window(mean, centre))
        ax.set_title(title)
    scale_bar(axes[0, 1], 1, voxel_mm(run))
    fig.supxlabel("Mean of all slices", fontsize=14)
    save(fig, folder, "untwist_mean_slice")


def plot_rotation(run: AnimalRun, folder: str) -> None:
    angle = int(load_recovered(run)["angle"])
    atlas = load_atlas(run)
    shift = int(load_recovered(run)["shift"])
    before, after = load_tissue(run, "UntwistSample"), load_tissue(run, "RotateSample")
    slices = example_slices(run, len(atlas.data))

    sl = slices[UNTWIST_LEVEL]
    fig, axes = new_row(3, size=4)
    show(axes[0, 0], window(before[sl], centroid(before[sl])))
    show(axes[0, 1], window(after[sl], centroid(after[sl])))
    labels = atlas.data[sl + shift]
    show(axes[0, 2], window_rgb(annotation_rgb(labels, 0.0), centroid(labels)))
    for ax, title in zip(axes[0], ("Before", f"Rotated by {angle}°", "Atlas")):
        ax.set_title(title)
    scale_bar(axes[0, 2], 1, voxel_mm(run))
    save(fig, folder, "rotate_against_atlas")

    fig, axes = new_row(len(slices), rows=2)
    for column, (level, sl) in enumerate(slices.items()):
        show(axes[0, column], window(before[sl], centroid(before[sl])))
        show(axes[1, column], window(after[sl], centroid(after[sl])))
        axes[0, column].set_title(level)
    axes[0, 0].set_ylabel("Before")
    axes[1, 0].set_ylabel(f"Rotated by {angle}°")
    scale_bar(axes[1, -1], 1, voxel_mm(run))
    save(fig, folder, "rotate_all_levels")


def plot_mask(run: AnimalRun, folder: str) -> None:
    values = load_recovered(run)
    x, y, radius = values["circle"]
    margin = int(values["margin"])
    before = load_tissue(run, "RotateSample")
    after = load_tissue(run, "CylindricalMaskSample")
    biggest = get_biggest_slice(before)

    fig, ax = new_panel(6, 6)
    show(ax, biggest)
    ax.set_facecolor("black")  # the circle can reach outside the volume
    ax.add_patch(Circle((x, y), radius, fill=False, color="NR_GREY", lw=2, ls="--"))
    if margin > 0:
        ax.add_patch(Circle((x, y), radius + margin, fill=False, color="NR_BLUE", lw=3))
    half = radius + max(margin, 0) + 12
    ax.set_xlim(x - half, x + half)
    ax.set_ylim(y + half, y - half)
    scale_bar(ax, 1, voxel_mm(run))
    # margin 0 and "nothing was cut" both leave only the fitted circle.
    ax.set_title("Mask circle on the largest slice")
    save(fig, folder, "mask_circle")

    removed = np.where(after == 0, before, 0)
    share = 100 * np.count_nonzero(removed) / np.count_nonzero(before)
    for name, view in (("top", top_view), ("side", side_view)):
        fig, ax = image_panel(_middle_rows(view(before), 130).shape)
        show(ax, _middle_rows(view(after), 130))
        rows, cols = np.nonzero(_middle_rows(view(removed), 130))
        ax.scatter(cols, rows, s=1.5, color=TISSUE_COLOR, lw=0, rasterized=True)
        scale_bar(ax, 2, voxel_mm(run))
        ax.set_title(f"Removed by the mask: {share:.2g}% of tissue voxels")
        save(fig, folder, f"mask_removed_{name}")


def plot_trim(run: AnimalRun, folder: str) -> None:
    box = load_recovered(run)["trim"]
    tissue = load_tissue(run, "CylindricalMaskSample")
    for name, view, rows in (("top", top_view, box[2]), ("side", side_view, box[1])):
        image = view(tissue)
        fig, ax = image_panel(image.shape)
        show(ax, image)
        corner = (box[0, 0] - 0.5, rows[0] - 0.5)
        size = np.ptp(box[0]), np.ptp(rows)
        ax.add_patch(Rectangle(corner, *size, fill=False, color="NR_BLUE", lw=2.5))
        scale_bar(ax, 2, voxel_mm(run))
        ax.set_title("Bounding box kept by the trim")
        save(fig, folder, f"trim_box_{name}")

    front = tissue.max(axis=0)
    fig, ax = image_panel(front.shape, width=9)
    show(ax, front)
    corner = (box[2, 0] - 0.5, box[1, 0] - 0.5)
    size = np.ptp(box[2]), np.ptp(box[1])
    ax.add_patch(Rectangle(corner, *size, fill=False, color="NR_BLUE", lw=2.5))
    scale_bar(ax, 2, voxel_mm(run))
    ax.set_title("Bounding box kept by the trim")
    save(fig, folder, "trim_box_front")


# ──────────────────────────────────────────────────────
# 3.1 Subsection: Helper Functions
# ──────────────────────────────────────────────────────
def window_rgb(image: NDArray, centre: tuple[float, float]) -> NDArray:
    return np.stack([window(image[..., c], centre) for c in range(3)], axis=-1)


def _content_shift(values: dict[str, NDArray]) -> NDArray:
    """How far the cord centre moved; the fitted transform maps after to before."""
    angle = np.radians(values["untwist_angle"])
    x, y = values["untwist_translation"].T
    back_x = np.cos(angle) * x + np.sin(angle) * y
    back_y = -np.sin(angle) * x + np.cos(angle) * y
    return -np.column_stack([back_x, back_y])


def _middle_rows(image: NDArray, half: int = VIEW_HALF) -> NDArray:
    middle = image.shape[0] // 2
    return image[max(0, middle - half) : middle + half]


def _slug(step: str) -> str:
    return STEP_LABELS[step].lower().replace(" ", "_")


def _outline_map(volume: NDArray) -> NDArray:
    """(slice, direction) cord radius divided by the slice's mean radius.

    The radius is the 90th percentile of the voxel distances in a direction,
    so thin roots outside the cord do not define the outline.
    """
    out = np.full((len(volume), ANGLE_BINS), np.nan)
    for sl, image in enumerate(volume):
        rows, cols = np.nonzero(image > 0)
        if len(rows) < ANGLE_BINS:
            continue
        rows, cols = rows - np.median(rows), cols - np.median(cols)
        angle = np.degrees(np.arctan2(rows, cols)) % 360
        bins = (angle / 360 * ANGLE_BINS).astype(int) % ANGLE_BINS
        distance = np.hypot(rows, cols)
        order = np.lexsort((distance, bins))
        ends = np.cumsum(np.bincount(bins, minlength=ANGLE_BINS))
        starts = np.concatenate(([0], ends[:-1]))
        pick = np.minimum(starts + (0.9 * (ends - starts)).astype(int), len(order) - 1)
        radius = np.where(ends > starts, distance[order][pick], np.nan)
        out[sl] = radius / np.nanmean(radius)
    return out


if __name__ == "__main__":
    main()
