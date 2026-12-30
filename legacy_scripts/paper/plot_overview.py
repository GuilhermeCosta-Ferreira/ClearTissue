"""Overview figures: the two-pass flow with real images, and 3D surface views.

Run from the repo root, after prepare_data.py:
    poetry run python scripts/paper/plot_overview.py
"""

# ================================================================
# 0. Section: IMPORTS
# ================================================================
import numpy as np
import matplotlib.pyplot as plt

from numpy.typing import NDArray
from scipy.ndimage import binary_erosion, gaussian_filter

from cleartissue.domain_model.analysis.cord_profile import keep_main_component

from paper_common import (
    CELL_COLOR,
    EXAMPLES,
    MUTED_COLOR,
    REGISTRATION_STEP,
    STEP_EXAMPLES,
    AnimalRun,
    crop_limits,
    find_step,
    hide_axes,
    image_panel,
    load_atlas,
    load_cells,
    load_recovered,
    load_tissue,
    save,
    show,
)
from plot_pipeline2_steps import StepSummary, summarise_steps

# ================================================================
# 1. Section: Inputs
# ================================================================
FLOW_LEVEL: str = "L3"  # cross-section shown next to each step
FLOW_HALF: int = 75  # rows kept around the straightened cord
AZIMUTH: float = 25.0  # degrees around the dorso-ventral axis
ELEVATION: float = 35.0  # degrees above the horizontal plane
SURFACES: dict[str, str] = {
    "OrientSample": "As imaged",
    "StretchSample": "Straightened",
    "EmptySpaceTrimSample": "Trimmed",
    REGISTRATION_STEP: "Registered",
}


# ================================================================
# 2. Section: Functions
# ================================================================
def main() -> None:
    for run in STEP_EXAMPLES:
        folder = f"{run.mouse}/00_overview"
        plot_flow(run, summarise_steps(run), folder)
        plot_surfaces(run, folder)
    atlas = load_atlas(EXAMPLES[0]).data
    _save_surface(render_surface(atlas > 0), "Atlas", "atlas", "surface_atlas")


def plot_flow(run: AnimalRun, steps: dict[str, StepSummary], folder: str) -> None:
    """One row per step: what it does, the cord from the top, one section."""
    start, end = crop_limits(run)
    values = load_recovered(run)
    rows = [
        ("OrientSample", "Orient", "Match axes and voxel\nsize with the atlas"),
        (
            "StretchSample",
            "Straighten",
            f"Then choose the ends by eye:\n{start} to {end}",
        ),
        ("StartEndTransformtaion", "Crop ends", f"Keep slices {start} to {end}"),
        ("UntwistSample", "Untwist", "Align each slice to\nthe ones before it"),
        ("RotateSample", "Rotate", f"Dorsal side up:\n{int(values['angle'])}°"),
        (
            "CylindricalMaskSample",
            "Cylinder mask",
            "Remove what lies\noutside the cord",
        ),
        ("EmptySpaceTrimSample", "Trim", "Crop to the\nbounding box"),
        (REGISTRATION_STEP, "Register", "Warp each slice to\nits atlas slice"),
    ]
    longest = max(steps[step].top.shape[1] for step, _, _ in rows)
    images = [
        steps[s].top if s == "OrientSample" else _middle_rows(steps[s].top)
        for s, _, _ in rows
    ]
    heights = [max(image.shape[0], 2 * FLOW_HALF) for image in images]
    fig, axes = plt.subplots(
        len(rows),
        3,
        figsize=(15, 9.2 * sum(heights) / longest + 1.5),
        height_ratios=heights,
        width_ratios=[3.6, 9.2, 1.4],
        layout="constrained",
    )
    for (text_ax, cord_ax, slice_ax), (step, name, note), image in zip(
        axes, rows, images
    ):
        reused = find_step(run.mouse, run.pipeline_id, step)[0] != run.pipeline_id
        hide_axes(text_ax)
        text_ax.text(
            0, 0.95, name, fontsize=17, fontweight="bold", va="top", color="black"
        )
        text_ax.text(0, 0.6, note, fontsize=12, va="top", color=MUTED_COLOR)
        # Bar at the left edge: which pipeline computes this step.
        text_ax.axvline(
            -0.05, color="NR_GREY" if reused else "NR_RED", lw=6, clip_on=False
        )
        text_ax.set_xlim(-0.05, 1)
        text_ax.set_ylim(0, 1)
        show(cord_ax, image)
        cord_ax.set_xlim(-0.5, longest - 0.5)
        cord_ax.set_anchor("W")
        show(slice_ax, steps[step].slices[FLOW_LEVEL])
    axes[0, 2].set_title(FLOW_LEVEL, fontsize=14)
    # The ground-truth cord was done in one run, so it has nothing to explain.
    if find_step(run.mouse, run.pipeline_id, "StretchSample")[0] != run.pipeline_id:
        fig.legend(
            [plt.Line2D([], [], color=c, lw=6) for c in ("NR_GREY", "NR_RED")],
            ["Pipeline 1, reused by pipeline 2", "Pipeline 2"],
            loc="outside upper left",
            ncols=2,
            frameon=False,
            fontsize=14,
        )
    save(fig, folder, "pipeline_flow")


def plot_surfaces(run: AnimalRun, folder: str) -> None:
    for step, title in SURFACES.items():
        tissue = load_tissue(run, step) > 0
        name = title.lower().replace(" ", "_")
        _save_surface(render_surface(tissue), title, folder, f"surface_{name}")
        # Without roots and debris the cord's own shape is easier to see.
        clean = keep_main_component(tissue, erosion_iterations=2)
        _save_surface(render_surface(clean), title, folder, f"surface_{name}_clean")

    cord = keep_main_component(load_tissue(run, REGISTRATION_STEP), 2)
    cells = np.argwhere(load_cells(run, REGISTRATION_STEP) >= 0.5)
    image, origin = _render(cord)
    screen = _project(cells)[:, :2] - origin
    fig, ax = image_panel(image.shape)
    ax.imshow(image, cmap="gray", vmin=-1.5, vmax=1)  # pale, so the cells stand out
    ax.scatter(
        screen[:, 1],
        screen[:, 0],
        s=0.6 if len(cells) > 5000 else 14,
        color=CELL_COLOR,
        lw=0,
        alpha=0.35 if len(cells) > 5000 else 1,
        rasterized=True,
    )
    hide_axes(ax)
    ax.set_title("Registered cells")
    save(fig, folder, "surface_registered_cells")


def render_surface(mask: NDArray) -> NDArray:
    """Shaded picture of a binary volume seen from AZIMUTH and ELEVATION."""
    return _render(mask)[0]


# ──────────────────────────────────────────────────────
# 2.1 Subsection: Helper Functions
# ──────────────────────────────────────────────────────
def _middle_rows(image: NDArray) -> NDArray:
    middle = image.shape[0] // 2
    return image[max(0, middle - FLOW_HALF) : middle + FLOW_HALF]


def _save_surface(image: NDArray, title: str, folder: str, name: str) -> None:
    fig, ax = image_panel(image.shape)
    ax.imshow(image, cmap="gray", vmin=0, vmax=1)
    hide_axes(ax)
    ax.set_title(title)
    save(fig, folder, name)


def _project(points: NDArray) -> NDArray:
    """(screen row, screen column, closeness) of voxel coordinates."""
    along, down, across = points.astype(np.float32).T
    azimuth, elevation = np.radians(AZIMUTH), np.radians(ELEVATION)
    column = np.cos(azimuth) * along - np.sin(azimuth) * across
    away = np.sin(azimuth) * along + np.cos(azimuth) * across
    row = np.cos(elevation) * down - np.sin(elevation) * away
    closeness = -np.sin(elevation) * down - np.cos(elevation) * away
    return np.column_stack([row, column, closeness])


def _render(mask: NDArray) -> tuple[NDArray, NDArray]:
    """Depth-buffer the surface voxels, then light the depth map.

    Returns the picture (NaN outside the object) and the screen position of
    its top left pixel.
    """
    mask = np.pad(mask, 1)
    surface = np.argwhere(mask & ~binary_erosion(mask)) - 1
    screen = _project(surface)
    margin = 6
    origin = np.floor(screen[:, :2].min(axis=0)) - margin
    pixel = np.round(screen[:, :2] - origin).astype(int)
    height, width = pixel.max(axis=0) + margin + 1

    # Each voxel covers 3 x 3 pixels, so rotation leaves no holes.
    offsets = np.array([(r, c) for r in (-1, 0, 1) for c in (-1, 0, 1)])
    rows = (pixel[:, 0, None] + offsets[:, 0]).ravel()
    cols = (pixel[:, 1, None] + offsets[:, 1]).ravel()
    depth = np.repeat(screen[:, 2], len(offsets))
    buffer = np.full(height * width, -np.inf, dtype=np.float32)
    np.maximum.at(buffer, rows * width + cols, depth)
    buffer = buffer.reshape(height, width)

    seen = np.isfinite(buffer)
    filled = np.where(seen, buffer, 0)
    weight = gaussian_filter(seen.astype(np.float32), 1.5)
    smooth = gaussian_filter(filled, 1.5) / np.maximum(weight, 1e-6)
    slope_row, slope_col = np.gradient(smooth)
    normal = np.stack([-slope_row, -slope_col, np.ones_like(smooth)])
    normal /= np.linalg.norm(normal, axis=0)
    light = np.array([-0.55, -0.35, 0.76])  # from the upper left, towards us
    shade = 0.25 + 0.7 * np.clip(np.tensordot(light, normal, axes=1), 0, 1)
    return np.where(seen, shade, np.nan), origin


if __name__ == "__main__":
    main()
