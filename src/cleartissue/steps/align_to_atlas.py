# ================================================================
# 0. Section: IMPORTS
# ================================================================
import numpy as np
import matplotlib.pyplot as plt

from numpy.typing import NDArray
from scipy.signal import find_peaks
from matplotlib.widgets import Slider
from pypeline import Step, StepRegistry
from cleartissue.types import Direction
from dataclasses import dataclass, field
from numpy.lib.stride_tricks import sliding_window_view

from ..actors import SampleBatch
from .utils import with_volumes, require_cell_volume


# ================================================================
# 1. Section: STEP
# ================================================================
@StepRegistry.register("align_to_atlas")
@dataclass
class AlignToAtlas(Step[SampleBatch, SampleBatch]):
    direction: Direction = "horizontal"
    stretch_range: list[float] = field(default_factory=lambda: [1.0, 1.0])
    stretch_step: float = 0.01
    plot: bool = False

    def run(self, data: SampleBatch) -> SampleBatch:
        # 1. Width of every slice, through its centre, along the chosen direction
        axis = 0 if self.direction == "horizontal" else 1
        tissue_profile = width_profile(data.tissue.data, axis)
        atlas_profile = width_profile(data.atlas.data, axis)

        # 2. Stretch and shift where the two profiles match best
        factor, shift = self.match(tissue_profile, atlas_profile)
        print(f"Align to atlas: stretch {factor:.2f}, shift {shift}")

        # 3. Stretch, then pad so tissue slice i faces atlas slice i
        n_atlas = data.atlas.shape[0]
        tissue = place(stretch_tissue(data.tissue.data, factor), shift, n_atlas)
        cells = place(stretch_cells(data.cells.data, factor), shift, n_atlas)
        return with_volumes(data, tissue, cells)

    def match(self, tissue: NDArray, atlas: NDArray) -> tuple[float, int]:
        # 1. Best stretch, then the candidate shifts for it, best first
        lo, hi = self.stretch_range
        factors = np.arange(lo, hi + self.stretch_step / 2, self.stretch_step)
        scores = [correlations(resize(tissue, f), atlas) for f in factors]
        # Factors where the tissue no longer fits in the atlas score NaN; argmax
        # would pick the first NaN, so they are skipped
        best_per_factor = np.array(
            [np.nanmax(s) if np.isfinite(s).any() else np.nan for s in scores]
        )
        best = int(np.nanargmax(best_per_factor))
        factor, shifts = float(factors[best]), ranked_peaks(scores[best])

        # 2. Optionally let the user pick another peak; otherwise take the best one
        if not self.plot:
            return factor, shifts[0]
        stretched = resize(tissue, factor)
        return factor, choose_shift(stretched, atlas, shifts, factors, best_per_factor)

    def validate_input(self, data: SampleBatch) -> None:
        require_cell_volume(data)
        if round(data.tissue.shape[0] * self.stretch_range[0]) > data.atlas.shape[0]:
            raise ValueError(
                "Tissue is longer than the atlas even at the lowest stretch"
            )

    def validate_output(self, output: SampleBatch) -> None:
        if output.tissue.shape[0] != output.atlas.shape[0]:
            raise ValueError("Tissue and atlas must have the same number of slices")


# ──────────────────────────────────────────────────────
# 1.1 Subsection: Profiles and correlation
# ──────────────────────────────────────────────────────
def width_profile(volume: NDArray, axis: int) -> NDArray:
    profile = np.zeros(volume.shape[0])
    for sl, image in enumerate(volume):
        mask = np.nan_to_num(image) > 0
        if not mask.any():
            continue
        row, col = np.round(np.argwhere(mask).mean(axis=0)).astype(int)
        profile[sl] = mask[row, :].sum() if axis == 0 else mask[:, col].sum()
    return profile


def resize(profile: NDArray, factor: float) -> NDArray:
    # Same sampling as stretch_tissue, so the chosen shift matches the volume
    return np.interp(
        source_positions(len(profile), factor), np.arange(len(profile)), profile
    )


def correlations(tissue: NDArray, atlas: NDArray) -> NDArray:
    if len(tissue) > len(atlas):
        return np.array([np.nan])
    # Pearson for every shift at once: each row is the atlas window at that shift
    windows = sliding_window_view(atlas, len(tissue))
    t = (tissue - tissue.mean()) / tissue.std()
    w = windows - windows.mean(axis=1, keepdims=True)
    std = w.std(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(std > 0, (w @ t) / (len(t) * std), np.nan)


def ranked_peaks(scores: NDArray) -> list[int]:
    series = np.where(np.isfinite(scores), scores, -np.inf)
    peaks, _ = find_peaks(series)
    if len(peaks) == 0:
        peaks = np.array([int(np.argmax(series))])
    return [int(p) for p in peaks[np.argsort(series[peaks])[::-1]]]


# ──────────────────────────────────────────────────────
# 1.2 Subsection: Moving the data
# ──────────────────────────────────────────────────────
def source_positions(n: int, factor: float) -> NDArray:
    # Where each new slice comes from in the old volume (slice centres line up)
    m = max(1, round(n * factor))
    return np.clip((np.arange(m) + 0.5) / factor - 0.5, 0, n - 1)


def stretch_tissue(volume: NDArray, factor: float) -> NDArray:
    if factor == 1:
        return volume
    z = source_positions(volume.shape[0], factor)
    low = np.floor(z).astype(int)
    high = np.minimum(low + 1, volume.shape[0] - 1)
    weight = (z - low)[:, None, None]
    return (1 - weight) * volume[low] + weight * volume[high]


def stretch_cells(volume: NDArray, factor: float) -> NDArray:
    if factor == 1:
        return volume
    n = volume.shape[0]
    m = max(1, round(n * factor))
    # Each cell moves to its new slice instead of being interpolated, so none is
    # copied or lost; two cells in one voxel add up
    out = np.zeros((m, *volume.shape[1:]), dtype=np.float32)
    z, row, col = np.nonzero(np.nan_to_num(volume) > 0)
    new_z = np.clip(np.round((z + 0.5) * factor - 0.5).astype(int), 0, m - 1)
    np.add.at(out, (new_z, row, col), volume[z, row, col])
    return out


def place(volume: NDArray, shift: int, n_atlas: int) -> NDArray:
    out = np.zeros((n_atlas, *volume.shape[1:]), dtype=volume.dtype)
    out[shift : shift + volume.shape[0]] = volume
    return out


# ──────────────────────────────────────────────────────
# 1.3 Subsection: Plot
# ──────────────────────────────────────────────────────
def choose_shift(
    tissue: NDArray,
    atlas: NDArray,
    shifts: list[int],
    factors: NDArray,
    best_per_factor: NDArray,
) -> int:
    # 1. Right: best correlation reached at each stretch
    fig, (profile_ax, stretch_ax) = plt.subplots(1, 2, figsize=(12, 4))
    plt.subplots_adjust(bottom=0.25)

    stretch_ax.plot(factors, best_per_factor, marker=".")
    stretch_ax.set_xlabel("stretch")
    stretch_ax.set_ylabel("best correlation")

    # 2. Left: tissue and atlas profiles at the candidate shift picked on the slider
    chosen = 0

    def draw(idx: int) -> None:
        shift = shifts[idx]
        profile_ax.clear()
        profile_ax.plot(atlas, label="atlas")
        profile_ax.plot(np.arange(len(tissue)) + shift, tissue, label="tissue")
        profile_ax.set_title(f"peak {idx + 1}/{len(shifts)} | shift {shift}")
        profile_ax.set_xlabel("atlas slice")
        profile_ax.set_ylabel("width")
        profile_ax.legend()
        fig.canvas.draw_idle()

    def update(value: float) -> None:
        nonlocal chosen
        chosen = int(value)
        draw(chosen)

    # 3. The candidate shown when the window closes is the one used
    draw(chosen)
    slider = None
    if len(shifts) > 1:
        slider_ax = plt.axes((0.2, 0.08, 0.6, 0.04))
        slider = Slider(slider_ax, "peak", 0, len(shifts) - 1, valinit=0, valstep=1)
        slider.on_changed(update)
    plt.show(block=True)
    return shifts[chosen]
