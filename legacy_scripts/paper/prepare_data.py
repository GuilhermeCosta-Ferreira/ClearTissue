"""Recover the values the pipeline does not save, and cache them for the plots.

The rotation angle, mask margin, atlas shift and per-slice untwist transforms
are chosen interactively or thrown away during a run. They are recovered here
by comparing the volume saved before a step with the one saved after it, so
the figures show what was really applied. Nothing under data/ is modified.

Writes OUTPUT_ROOT/cache/<mouse>.npz. Run once, before any plot_*.py, and again
after re-running a pipeline (delete the old .npz first):
    poetry run python scripts/paper/prepare_data.py
"""

# ================================================================
# 0. Section: IMPORTS
# ================================================================
import numpy as np
import SimpleITK as sitk

from numpy.typing import NDArray
from scipy.ndimage import rotate

from cleartissue.domain_model.analysis.cord_profile import elongation_profile
from cleartissue.domain_model.transformations.utils.noise import (
    get_biggest_slice,
    get_minimum_circle_params,
)

from paper_common import (
    CACHE_ROOT,
    COHORT,
    REGISTRATION_STEP,
    STEP_EXAMPLES,
    STEP_LABELS,
    AnimalRun,
    load_atlas,
    load_cells,
    load_tissue,
)

# ================================================================
# 1. Section: Inputs
# ================================================================
SKIP_EXISTING: bool = True
CROP_HALF: int = 110  # voxels around the cord used to fit the untwist
MIN_SHIFT_OVERLAP: int = 300  # slices tissue and atlas must share
SHIFT_RANGE: tuple[int, int] = (-150, 900)


# ================================================================
# 2. Section: Functions
# ================================================================
def main() -> None:
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    examples = {run.mouse for run in STEP_EXAMPLES}
    for run in dict.fromkeys(STEP_EXAMPLES + COHORT):
        path = CACHE_ROOT / f"{run.mouse}.npz"
        if SKIP_EXISTING and path.exists():
            continue
        values = recover_run(run, with_untwist=run.mouse in examples)
        np.savez_compressed(path, **values)
        print(
            f"{run.mouse}: angle {values['angle']}°, shift {values['shift']} "
            f"(r = {values['shift_r']:.3f}), margin {values['margin']}"
        )


def recover_run(run: AnimalRun, with_untwist: bool) -> dict[str, NDArray]:
    values: dict[str, NDArray] = {}
    if with_untwist:
        values |= recover_untwist(
            load_tissue(run, "StartEndTransformtaion"),
            load_tissue(run, "UntwistSample"),
        )
    values["angle"] = np.array(
        recover_angle(
            load_tissue(run, "UntwistSample"), load_tissue(run, "RotateSample")
        )
    )
    values |= recover_circle(
        load_tissue(run, "RotateSample"), load_tissue(run, "CylindricalMaskSample")
    )
    values["trim"] = bounding_box(load_tissue(run, "CylindricalMaskSample"))

    trimmed = load_tissue(run, "EmptySpaceTrimSample")
    registered = load_tissue(run, REGISTRATION_STEP)
    shift, score = recover_shift(trimmed, registered)
    values["shift"], values["shift_r"] = np.array(shift), np.array(score)
    values["n_slices"] = np.array(len(trimmed))

    atlas = load_atlas(run).data
    for direction in ("horizontal", "vertical"):
        values[f"tissue_{direction}"] = elongation_profile(trimmed, direction)
        values[f"atlas_{direction}"] = elongation_profile(atlas, direction)
    values["dice_before"] = dice_profile(trimmed, atlas, shift)
    values["dice_after"] = dice_profile(registered, atlas, 0, centre=False)

    values |= count_cells(run)
    return values


def recover_untwist(before: NDArray, after: NDArray) -> dict[str, NDArray]:
    """Rigid transform of every slice, fitted from the saved slice pairs.

    untwist_error is the mean absolute difference left over, relative to the
    slice's mean intensity; near 0 means the transform was found exactly.
    """
    n = len(before)
    angle, error = np.zeros(n), np.zeros(n)
    translation = np.zeros((n, 2))
    parameters = (0.0, 0.0, 0.0)
    for sl in range(n):
        if not before[sl].any() or not after[sl].any():
            continue
        parameters, error[sl] = _fit_rigid(before[sl], after[sl], parameters)
        angle[sl] = np.degrees(parameters[0])
        translation[sl] = parameters[1:]
    return {
        "untwist_angle": angle,
        "untwist_translation": translation,
        "untwist_error": error,
    }


def recover_angle(before: NDArray, after: NDArray) -> int:
    """The slider only gives whole degrees, so every one can be tried."""
    sl = len(before) // 2
    errors = {
        angle: float(np.abs(_rotated(before[sl], angle) - after[sl]).mean())
        for angle in range(-180, 181)
    }
    return min(errors, key=errors.__getitem__)


def recover_circle(before: NDArray, after: NDArray) -> dict[str, NDArray]:
    """Mask circle; margin is -1 when nothing was removed, so it is unknown."""
    (x, y), radius = get_minimum_circle_params(get_biggest_slice(before))
    rows, cols = np.ogrid[: before.shape[1], : before.shape[2]]
    distance = np.sqrt((cols - x) ** 2 + (rows - y) ** 2)
    removed = ((before > 0) & (after == 0)).any(axis=0)
    margin = -1
    if removed.any():
        kept = distance[(after > 0).any(axis=0)].max()
        margin = max(0, int(np.ceil(kept - radius)))
    return {
        "circle": np.array([x, y, radius]),
        "margin": np.array(margin),
        "removed_voxels": np.array(int(((before > 0) & (after == 0)).sum())),
    }


def recover_shift(tissue: NDArray, registered: NDArray) -> tuple[int, float]:
    """Atlas slice = tissue slice + shift, from the per-slice mean intensity."""
    a, b = _mean_intensity(tissue), _mean_intensity(registered)
    best = (-1, -np.inf)
    for shift in range(*SHIFT_RANGE):
        target = np.arange(len(a)) + shift
        inside = (target >= 0) & (target < len(b))
        x, y = a[inside], b[target[inside]]
        valid = np.isfinite(x) & np.isfinite(y)
        if valid.sum() < MIN_SHIFT_OVERLAP:
            continue
        score = float(np.corrcoef(x[valid], y[valid])[0, 1])
        if score > best[1]:
            best = (shift, score)
    return best


def dice_profile(
    tissue: NDArray, atlas: NDArray, shift: int, centre: bool = True
) -> NDArray:
    """Mask overlap per atlas slice; NaN where there is no tissue."""
    dice = np.full(len(atlas), np.nan)
    for sl in range(len(tissue)):
        target = sl + shift
        if not 0 <= target < len(atlas) or not tissue[sl].any():
            continue
        fixed, moving = atlas[target] > 0, tissue[sl] > 0
        if centre:
            moving = _centre_on(moving, fixed)
        dice[target] = 2 * (fixed & moving).sum() / (fixed.sum() + moving.sum())
    return dice


def count_cells(run: AnimalRun) -> dict[str, NDArray]:
    """Cells after each step, as occupied voxels and as summed voxel values."""
    voxels, totals = [], []
    for step in STEP_LABELS:
        cells = load_cells(run, step)
        voxels.append(int(np.count_nonzero(cells > 0)))
        totals.append(float(cells.sum(dtype=np.float64)))
    return {"cell_voxels": np.array(voxels), "cell_totals": np.array(totals)}


def bounding_box(volume: NDArray) -> NDArray:
    """((start, stop) per axis) of the non-zero voxels."""
    box = []
    for axis in range(3):
        others = tuple(a for a in range(3) if a != axis)
        filled = np.flatnonzero((volume != 0).any(axis=others))
        box.append((filled[0], filled[-1] + 1))
    return np.array(box)


# ──────────────────────────────────────────────────────
# 2.1 Subsection: Helper Functions
# ──────────────────────────────────────────────────────
def _fit_rigid(
    moving: NDArray, fixed: NDArray, start: tuple[float, ...]
) -> tuple[tuple[float, ...], float]:
    rows, cols = np.nonzero(moving > 0)
    centre = (float(cols.mean()), float(rows.mean()))
    moving_image, fixed_image = (sitk.GetImageFromArray(x) for x in (moving, fixed))

    transform = sitk.Euler2DTransform()
    transform.SetCenter(centre)
    transform.SetParameters(start)

    method = sitk.ImageRegistrationMethod()
    method.SetMetricAsMeanSquares()
    method.SetInterpolator(sitk.sitkLinear)
    method.SetOptimizerAsRegularStepGradientDescent(1.0, 1e-4, 200, 0.5)
    method.SetOptimizerScalesFromPhysicalShift()
    method.SetInitialTransform(transform, inPlace=True)

    left = max(0, int(centre[0]) - CROP_HALF)
    right = min(moving.shape[1], int(centre[0]) + CROP_HALF)
    method.Execute(fixed_image[left:right, :], moving_image)

    resampled = sitk.GetArrayFromImage(
        sitk.Resample(moving_image, fixed_image, transform, sitk.sitkLinear, 0.0)
    )
    inside = (fixed > 0) | (resampled > 0)
    error = np.abs(resampled - fixed)[inside].mean() / fixed[inside].mean()
    return transform.GetParameters(), float(error)


def _rotated(image: NDArray, angle: int) -> NDArray:
    # Same call as RotateSample, so the right angle gives a zero difference.
    return rotate(image, angle=angle, reshape=False, order=1, mode="constant", cval=0)


def _mean_intensity(volume: NDArray) -> NDArray:
    profile = np.full(len(volume), np.nan)
    for sl, image in enumerate(volume):
        if (image > 0).any():
            profile[sl] = image[image > 0].mean()
    return profile


def _centre_on(moving: NDArray, fixed: NDArray) -> NDArray:
    rows, cols = np.nonzero(moving)
    target_rows, target_cols = np.nonzero(fixed)
    rows = rows + int(round(target_rows.mean() - rows.mean()))
    cols = cols + int(round(target_cols.mean() - cols.mean()))
    keep = (rows >= 0) & (rows < fixed.shape[0]) & (cols >= 0) & (cols < fixed.shape[1])
    out = np.zeros_like(fixed)
    out[rows[keep], cols[keep]] = True
    return out


if __name__ == "__main__":
    main()
