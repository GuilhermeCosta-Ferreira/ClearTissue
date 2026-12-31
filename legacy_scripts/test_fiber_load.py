# ================================================================
# 0. Section: IMPORTS
# ================================================================
import zarr

import matplotlib.pyplot as plt

import numpy as np

from pathlib import Path
from numpy.typing import NDArray
from matplotlib.patches import Circle
from skimage.filters import threshold_otsu
from skimage.measure import label
from skimage.morphology import dilation, disk, erosion

# ================================================================
# 1. Section: INPUTS
# ================================================================
VOLUME_PATH: Path = Path("/Volumes/GuiNR")
DATA: Path = (
    VOLUME_PATH / "Spark/Gait Imbalance/TH Cords/57_retro_fast_TH_1/640_TH_raw.zarr"
)

LEVEL: str = "level_01"
AXIS: int = 1
SLICE_INDEX: int | None = (17448 // 4) * 3
BACKGROUND_THRESHOLD: int = 30

INITIAL_RADIUS: int = 100
STARTING_POSITION: tuple[float, float] = (5035.6, 165.9)
END_RADIUS: float = 5
SHRINK: float = 3 / 4  # radius multiplier per iteration until END_RADIUS
MAX_ITER: int = 100
TOLERANCE: float = (
    0.5  # pixels; stop once the center moves less than this at END_RADIUS
)

OPENING_RADIUS: int = 2  # disk radius for erosion then dilation on the Otsu mask


# ================================================================
# 2. Section: FUNCTIONS
# ================================================================
def fetch_zarr(path: Path, level: str) -> zarr.Array:
    """Open one resolution level lazily, without reading any voxel data."""
    root = zarr.open_group(path, mode="r")
    arr = root[level]
    if not isinstance(arr, zarr.Array):
        raise TypeError(f"Level {level} is a group, not an array")
    return arr


def load_slice(arr: zarr.Array, axis: int, index: int) -> NDArray:
    """Read a single 2D slice; zarr only fetches the chunks that intersect it."""
    selection: list[int | slice] = [slice(None)] * arr.ndim
    selection[axis] = index
    return np.asarray(arr[tuple(selection)])


def zero_background(image: NDArray, threshold: int) -> NDArray:
    """Set every pixel below `threshold` to 0, in place."""
    image[image < threshold] = 0
    return image


def show_slice(image: NDArray, title: str) -> None:
    """Plot one 2D slice in grayscale, clipped at the 99.5th percentile."""
    fig, ax = plt.subplots()
    ax.imshow(image, cmap="gray", vmin=0, vmax=float(np.percentile(image, 99.9)))
    ax.set_title(title)
    plt.show()


def show_slice_with_circles(
    image: NDArray,
    centers: list[tuple[float, float]],
    radii: list[float],
    title: str,
    cmap: str = "viridis",
) -> None:
    """Plot one 2D slice with circles colored by their order along `cmap`."""
    fig, ax = plt.subplots()
    ax.imshow(image, cmap="gray", vmin=0, vmax=float(np.percentile(image, 99.5)))
    colors = plt.get_cmap(cmap)(np.linspace(0, 1, len(centers)))
    for (col, row), radius, color in zip(centers, radii, colors):
        ax.add_patch(
            Circle((col, row), radius, fill=False, edgecolor=color, linewidth=1)
        )
    ax.set_title(title)
    plt.show(block=False)


def next_center(
    image: NDArray, center: tuple[float, float], radius: float
) -> tuple[float, float]:
    """Intensity-weighted mean (x, y) of the pixels inside the circle."""
    x, y = center
    rows, cols = np.ogrid[: image.shape[0], : image.shape[1]]
    weights = image * ((cols - x) ** 2 + (rows - y) ** 2 <= radius**2)
    total = weights.sum()
    return (weights * cols).sum() / total, (weights * rows).sum() / total


def mean_shift(
    image: NDArray, start: tuple[float, float], start_radius: float
) -> tuple[list[tuple[float, float]], list[float]]:
    """Shrink the circle to END_RADIUS, then iterate until stable or MAX_ITER."""
    centers, radii = [start], [start_radius]
    radius = start_radius
    for _ in range(MAX_ITER):
        center = next_center(image, centers[-1], radius)
        moved = float(np.hypot(center[0] - centers[-1][0], center[1] - centers[-1][1]))
        centers.append(center)
        radii.append(radius)
        if radius == END_RADIUS and moved <= TOLERANCE:
            print(f"stabilized after {len(centers) - 1} iterations")
            return centers, radii
        radius = max(radius * SHRINK, END_RADIUS)
    print(f"stopped at MAX_ITER ({MAX_ITER})")
    return centers, radii


def show_circle_otsu(
    image: NDArray, center: tuple[float, float], radius: float
) -> None:
    """Plot the circle's pixels, their Otsu mask, and that mask highlighted on the full slice."""
    x, y = center
    r0, c0 = max(int(y - radius), 0), max(int(x - radius), 0)
    patch = image[r0 : int(y + radius) + 1, c0 : int(x + radius) + 1]
    rows, cols = np.ogrid[r0 : r0 + patch.shape[0], c0 : c0 + patch.shape[1]]
    inside = (cols - x) ** 2 + (rows - y) ** 2 <= radius**2
    masked = np.where(inside, patch, 0)
    threshold = threshold_otsu(patch[inside])

    otsu = masked > threshold
    footprint = disk(OPENING_RADIUS)
    opened = dilation(erosion(otsu, footprint), footprint)  # breaks thin bridges
    labels = label(opened)

    # Groups the opening erased entirely come back unchanged, each with a new label
    original = label(otsu)
    erased = np.setdiff1d(np.unique(original[original > 0]), original[opened])
    for i, group in enumerate(erased, start=int(labels.max()) + 1):
        labels[original == group] = i
    print(f"restored {erased.size} groups erased by the opening")
    labels = label(labels > 0)
    n_groups = int(labels.max())
    print(f"Otsu mask: {n_groups} connected groups")
    overlay = np.zeros(image.shape, dtype=labels.dtype)
    overlay[r0 : r0 + otsu.shape[0], c0 : c0 + otsu.shape[1]] = labels

    fig, (ax_masked, ax_otsu) = plt.subplots(1, 2)
    ax_masked.imshow(masked, cmap="gray")
    ax_masked.set_title("inside last circle")
    ax_otsu.imshow(
        np.ma.masked_equal(labels, 0) % 20,
        cmap="tab20",
        vmin=0,
        vmax=19,
        interpolation="nearest",
    )
    ax_otsu.set_title(f"Otsu > {threshold:.0f}")

    fig_full, ax_full = plt.subplots()
    ax_full.imshow(image, cmap="gray", vmin=0, vmax=float(np.percentile(image, 99.5)))
    ax_full.imshow(
        np.ma.masked_equal(overlay, 0) % 20,
        cmap="tab20",
        vmin=0,
        vmax=19,
        interpolation="nearest",
        alpha=0.8,
    )
    ax_full.set_title(f"Otsu groups on slice ({n_groups})")
    plt.show()


# ================================================================
# 3. Section: MAIN
# ================================================================
if __name__ == "__main__":
    arr = fetch_zarr(DATA, LEVEL)
    print(f"{LEVEL}: shape {arr.shape}, chunks {arr.chunks}, dtype {arr.dtype}")

    index = arr.shape[AXIS] // 2 if SLICE_INDEX is None else SLICE_INDEX
    image = load_slice(arr, AXIS, index)
    print(
        f"loaded slice {index} on axis {AXIS}: {image.shape}, {image.nbytes / 1e6:.1f} MB"
    )

    image = zero_background(image, BACKGROUND_THRESHOLD)
    centers, radii = mean_shift(image, STARTING_POSITION, INITIAL_RADIUS)
    print(f"final center (x, y): {centers[-1]}")

    show_slice_with_circles(
        image,
        centers,
        radii,
        f"{LEVEL}, axis {AXIS}, slice {index}",
    )
    show_circle_otsu(image, centers[-1], radii[-1])
