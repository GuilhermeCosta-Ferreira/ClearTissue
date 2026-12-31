"""Shared inputs, loaders and drawing helpers for the paper figure scripts.

Every plot_*.py in this folder imports from here, so the animals, output
formats and colours are changed once, in the INPUTS section below. Importing
nrstyle applies the NR matplotlib style to every figure.
"""

# ================================================================
# 0. Section: IMPORTS
# ================================================================
import json
import h5py

import numpy as np
import nrstyle  # noqa: F401  (applies the NR style on import)
import matplotlib.pyplot as plt

from pathlib import Path
from functools import lru_cache
from dataclasses import dataclass
from numpy.typing import NDArray
from matplotlib.axes import Axes
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from cleartissue.domain_model.data import Atlas, ClearVolume, TissueType
from cleartissue.adapters.RawDataLoader import RawDataLoader
from cleartissue.adapters.StepDataLoader import StepDataLoader
from cleartissue.adapters.StepManifestRepository import StepManifestRepository
from cleartissue.domain_model.analysis import spinal_level_bounds
from cleartissue.service.ClearTissueProject import ClearTissueProject


# ================================================================
# 1. Section: Types
# ================================================================
@dataclass(frozen=True)
class AnimalRun:
    mouse: str
    pipeline_id: int  # the full run; steps it reused are followed to pipeline 1


# ================================================================
# 2. Section: Inputs
# ================================================================
TISSUE_TYPE: TissueType = TissueType.SPINAL_CORD

# Animals drawn step by step. Both have an atlas shift the current code allows.
EXAMPLES: tuple[AnimalRun, ...] = (AnimalRun("211B", 2), AnimalRun("79E", 2))

# Cord with virus-labelled cells, used to validate the pipeline.
GROUND_TRUTH: AnimalRun = AnimalRun("01GT-Virus", 10)
STEP_EXAMPLES: tuple[AnimalRun, ...] = (*EXAMPLES, GROUND_TRUTH)

# Every cord with pipelines 1 and 2, pooled: which are WT and which are MCI is
# not recorded here. Left out: the EES paddle cords, 32B (older step list,
# never cropped) and 209B (no raw data).
COHORT: tuple[AnimalRun, ...] = (
    AnimalRun("31E", 3),
    AnimalRun("32E", 2),
    AnimalRun("33E", 2),
    AnimalRun("79E", 2),
    AnimalRun("81E", 2),
    AnimalRun("116Rest", 2),
    AnimalRun("117Rest", 2),
    AnimalRun("120Rest", 2),
    AnimalRun("121Rest", 2),
    AnimalRun("122Rest", 2),
    AnimalRun("188R", 2),
    AnimalRun("189R", 2),
    AnimalRun("190R", 2),
    AnimalRun("191R", 2),
    AnimalRun("193R", 2),
    AnimalRun("194B", 2),
    AnimalRun("195B", 2),
    AnimalRun("196B", 2),
    AnimalRun("198B", 2),
    AnimalRun("210B", 2),
    AnimalRun("211B", 2),
    AnimalRun("212B", 2),
)

# Spinal levels whose middle slice is followed through every step.
LEVELS: tuple[str, ...] = ("C4", "C7", "T4", "T10", "L3", "L5")

OUTPUT_ROOT: Path = Path("out/paper")
CACHE_ROOT: Path = OUTPUT_ROOT / "cache"
FORMATS: tuple[str, ...] = ("svg", "png")
PNG_DPI: int = 200

TISSUE_CMAP: str = "gray"
TISSUE_COLOR: str = "NR_RED"
ATLAS_COLOR: str = "NR_DARK_BLUE"
CELL_COLOR: str = "NR_RED"
MUTED_COLOR: str = "#6B6E70"
WINDOW_HALF: int = 75  # half-size, in voxels, of the cross-section panels
ATLAS_ASPECT: float = 101 / 129  # height / width of an atlas cross-section

# Text stays text in the SVG, so labels can be edited in Illustrator.
plt.rcParams["svg.fonttype"] = "none"

# Class name in the manifests -> label on the figures, in pipeline order.
STEP_LABELS: dict[str, str] = {
    "RegularizeSample": "Regularize",
    "OrientSample": "Orient",
    "StretchSample": "Straighten",
    "StartEndTransformtaion": "Crop ends",
    "UntwistSample": "Untwist",
    "RotateSample": "Rotate",
    "CylindricalMaskSample": "Cylinder mask",
    "EmptySpaceTrimSample": "Trim",
    "InverseSizeMatchedTissueRegistration": "Register",
}
REGISTRATION_STEP: str = "InverseSizeMatchedTissueRegistration"
CORD_REGIONS: dict[str, str] = {
    "C": "Cervical",
    "T": "Thoracic",
    "L": "Lumbar",
    "S": "Sacral",
    "Co": "Coccygeal",
}


# ================================================================
# 3. Section: Loading
# ================================================================
@lru_cache(maxsize=64)
def load_project(mouse: str) -> ClearTissueProject:
    return ClearTissueProject.load(mouse=mouse, tissue_type=TISSUE_TYPE)


@lru_cache(maxsize=256)
def find_step(mouse: str, pipeline_id: int, step_name: str) -> tuple[int, int]:
    """(pipeline_id, step_id) that really holds the data of a step.

    Reused steps only have a redirect manifest, so the redirect is followed.
    """
    source = load_project(mouse).source
    manifests = StepManifestRepository(source)
    for path in source.pipeline_path(pipeline_id).glob("step_*/manifest.json"):
        manifest = json.loads(path.read_text())
        if manifest["step_name"] == step_name:
            found = manifests.resolve_manifest(pipeline_id, int(manifest["step_id"]))
            return found.pipeline_id, found.step_id
    raise FileNotFoundError(f"{mouse} pipeline {pipeline_id} has no {step_name}")


def has_step(run: AnimalRun, step_name: str) -> bool:
    try:
        find_step(run.mouse, run.pipeline_id, step_name)
    except FileNotFoundError:
        return False
    return True


@lru_cache(maxsize=2)
def load_volume(run: AnimalRun, step_name: str) -> ClearVolume:
    loader = StepDataLoader(load_project(run.mouse).source)
    pipeline_id, step_id = find_step(run.mouse, run.pipeline_id, step_name)
    tissue = loader.load_tissue(pipeline_id, step_id)
    # Straighten and untwist leave NaN outside the sampled plane.
    data = np.nan_to_num(tissue.data.astype(np.float32, copy=False))
    return tissue.copy_with(data=data)


def saved_shape(run: AnimalRun, step_name: str) -> tuple[int, ...]:
    """Shape of a saved tissue volume, without reading its voxels."""
    source = load_project(run.mouse).source
    folder = source.step_path(*find_step(run.mouse, run.pipeline_id, step_name))
    with h5py.File(folder / f"{source.tissue_base_name}.hdf5", "r") as f:
        return f["data"].shape


def load_tissue(run: AnimalRun, step_name: str) -> NDArray:
    return load_volume(run, step_name).data


@lru_cache(maxsize=2)
def load_cells(run: AnimalRun, step_name: str) -> NDArray:
    loader = StepDataLoader(load_project(run.mouse).source)
    pipeline_id, step_id = find_step(run.mouse, run.pipeline_id, step_name)
    return loader.load_cells(pipeline_id, step_id).data.astype(np.float32)


@lru_cache(maxsize=1)
def load_atlas(run: AnimalRun) -> Atlas:
    loader = StepDataLoader(load_project(run.mouse).source)
    return loader.load_atlas(*find_step(run.mouse, run.pipeline_id, REGISTRATION_STEP))


@lru_cache(maxsize=1)
def load_segments() -> list[dict]:
    source = load_project(EXAMPLES[0].mouse).source
    return RawDataLoader(source).load_atlas_segments()


@lru_cache(maxsize=1)
def load_structures() -> dict[int, dict]:
    source = load_project(EXAMPLES[0].mouse).source
    return RawDataLoader(source).load_atlas_structures()


@lru_cache(maxsize=32)
def voxel_mm(run: AnimalRun) -> float:
    loader = StepDataLoader(load_project(run.mouse).source)
    step = find_step(run.mouse, run.pipeline_id, REGISTRATION_STEP)
    return float(loader.load_atlas(*step).resolution[0]) / 1000.0


def crop_limits(run: AnimalRun) -> tuple[int, int]:
    """(start_slice, end_slice) chosen by eye from pipeline 1."""
    config = load_project(run.mouse).io.load_pipeline_config(run.pipeline_id)
    params = config.step_params("StartEndTransformtaion")
    return int(params["start_slice"]), int(params["end_slice"])


def load_recovered(run: AnimalRun) -> dict[str, NDArray]:
    path = CACHE_ROOT / f"{run.mouse}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run prepare_data.py first")
    with np.load(path) as archive:
        return {key: archive[key] for key in archive.files}


# ================================================================
# 4. Section: Spinal levels
# ================================================================
def level_slices(atlas_length: int) -> dict[str, int]:
    """Middle atlas slice of every spinal level."""
    bounds = spinal_level_bounds(load_segments(), atlas_length)
    return {name: (start + end) // 2 for name, start, end in bounds}


def region_bounds(atlas_length: int) -> dict[str, tuple[int, int]]:
    """First and last atlas slice of C, T, L, S and Co."""
    bounds = spinal_level_bounds(load_segments(), atlas_length)
    grouped: dict[str, list[int]] = {}
    for name, start, end in bounds:
        grouped.setdefault(name.rstrip("0123456789"), []).extend((start, end))
    return {name: (min(v), max(v)) for name, v in grouped.items()}


def example_slices(run: AnimalRun, atlas_length: int) -> dict[str, int]:
    """Slice of the cropped cord (step 3 onwards) that sits on each of LEVELS."""
    shift = int(load_recovered(run)["shift"])
    n_slices = int(load_recovered(run)["n_slices"])
    slices = {name: level_slices(atlas_length)[name] - shift for name in LEVELS}
    return {name: sl for name, sl in slices.items() if 0 <= sl < n_slices}


def add_level_axis(ax: Axes, atlas_length: int, lines: bool = True) -> None:
    """Label an atlas-slice x axis with cord regions instead of slice numbers."""
    bounds = region_bounds(atlas_length)
    ax.set_xticks([(a + b) / 2 for a, b in bounds.values()], list(bounds))
    ax.tick_params(axis="x", length=0)
    if lines:
        for _, end in list(bounds.values())[:-1]:
            ax.axvline(end, color="NR_GREY", lw=1, zorder=0)
    ax.set_xlim(0, atlas_length)


# ================================================================
# 5. Section: Images
# ================================================================
def top_view(volume: NDArray) -> NDArray:
    """Maximum projection seen from dorsal; rostral is left."""
    return volume.max(axis=1).T


def side_view(volume: NDArray) -> NDArray:
    """Maximum projection seen from the side; rostral is left, dorsal up."""
    return volume.max(axis=2).T


def normalise(image: NDArray, percentile: float = 99.5) -> NDArray:
    """Scale to 0..1 with the foreground percentile as white."""
    foreground = image[image > 0]
    if foreground.size == 0:
        return np.zeros_like(image, dtype=float)
    return np.clip(image / np.percentile(foreground, percentile), 0.0, 1.0)


def centroid(image: NDArray) -> tuple[float, float]:
    rows, cols = np.nonzero(image > 0)
    if len(rows) == 0:
        return (image.shape[0] - 1) / 2, (image.shape[1] - 1) / 2
    return float(rows.mean()), float(cols.mean())


def window(
    image: NDArray, centre: tuple[float, float], half: int = WINDOW_HALF
) -> NDArray:
    """Square crop around centre, zero-padded where it leaves the image."""
    row, col = (int(round(c)) for c in centre)
    padded = np.pad(image, half)
    return padded[row : row + 2 * half, col : col + 2 * half]


def centred(image: NDArray, half: int = WINDOW_HALF) -> NDArray:
    return window(image, centroid(image), half)


def two_colour(tissue: NDArray, atlas: NDArray) -> NDArray:
    """RGB overlay on black: tissue red, atlas blue, white where both agree."""
    red, blue = np.array(to_rgb("NR_RED")), np.array(to_rgb("NR_BLUE"))
    rgb = normalise(tissue)[..., None] * red + normalise(atlas)[..., None] * blue
    return np.clip(rgb, 0.0, 1.0)


def annotation_rgb(labels: NDArray, background: float = 1.0) -> NDArray:
    """Paint atlas labels with the atlas' own region colours."""
    structures = load_structures()
    size = max(int(labels.max()), max(structures)) + 1
    lut = np.full((size, 3), background)
    for label, info in structures.items():
        lut[label] = np.array(info["rgb_triplet"]) / 255.0
    lut[0] = background
    return lut[labels.astype(int)]


# ================================================================
# 6. Section: Panels
# ================================================================
def new_panel(width: float, height: float) -> tuple[Figure, Axes]:
    return plt.subplots(figsize=(width, height), layout="constrained")


def new_row(
    n: int, size: float = 3.0, rows: int = 1, aspect: float = 1.0
) -> tuple[Figure, NDArray]:
    """Grid of image panels as a (rows, n) array; aspect is height / width."""
    return plt.subplots(
        rows,
        n,
        figsize=(size * n, size * aspect * rows + 0.6),
        layout="constrained",
        squeeze=False,
    )


def image_panel(shape: tuple[int, ...], width: float = 13.0) -> tuple[Figure, Axes]:
    """Panel sized to an image's aspect ratio, with room for a title."""
    return new_panel(width, width * shape[0] / shape[1] + 0.7)


def show(ax: Axes, image: NDArray, cmap: str = TISSUE_CMAP, **kwargs) -> None:
    """imshow without axes; grey images are stretched to 0..1 first."""
    if image.ndim == 2 and "vmin" not in kwargs and "norm" not in kwargs:
        image = normalise(image)
        kwargs |= {"vmin": 0.0, "vmax": 1.0}
    kwargs.setdefault("interpolation", "nearest")
    ax.imshow(image, cmap=cmap, **kwargs)
    hide_axes(ax)


def hide_axes(ax: Axes) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(False)


def scale_bar(
    ax: Axes, length_mm: float, mm_per_pixel: float, color: str = "white"
) -> None:
    """Horizontal bar in the lower right corner of an image panel."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()  # inverted on images: y0 is the bottom
    width, height = abs(x1 - x0), abs(y1 - y0)
    length = length_mm / mm_per_pixel
    thickness = 0.02 * min(width, height)
    left = max(x0, x1) - length - 0.04 * min(width, height)
    bottom = max(y0, y1) - 0.06 * height
    ax.add_patch(Rectangle((left, bottom), length, thickness, color=color, lw=0))
    label = f"{length_mm:g} mm" if length_mm >= 1 else f"{length_mm * 1000:g} µm"
    ax.text(
        left + length / 2,
        bottom - 0.02 * height,
        label,
        color=color,
        ha="center",
        va="bottom",
        fontsize=12,
    )


def save(fig: Figure, folder: str, name: str) -> None:
    """Write one figure in every FORMATS under OUTPUT_ROOT/folder."""
    directory = OUTPUT_ROOT / folder
    directory.mkdir(parents=True, exist_ok=True)
    for fmt in FORMATS:
        fig.savefig(directory / f"{name}.{fmt}", dpi=PNG_DPI)
    plt.close(fig)
    print(f"saved {directory / name}")
