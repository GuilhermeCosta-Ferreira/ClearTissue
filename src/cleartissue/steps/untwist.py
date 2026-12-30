# ================================================================
# 0. Section: IMPORTS
# ================================================================
import numpy as np
import SimpleITK as sitk

from typing import cast
from rich.progress import track
from numpy.typing import NDArray
from pypeline import Step, StepRegistry
from dataclasses import dataclass, replace

from ..actors import SampleBatch, ClearVolume
from ..registration import (
    Registrator,
    RegistrationConfig,
    RigidRegistration,
    RegistratorResampler,
)


# ================================================================
# 1. Section: STEP
# ================================================================
@StepRegistry.register("untwist")
@dataclass
class Untwist(Step[SampleBatch, SampleBatch]):
    tissue_registrator_params: dict
    cell_registrator_params: dict
    window_size: int = 250
    gap_size: int = 0
    slices_to_skip: int = 1

    def run(self, data: SampleBatch) -> SampleBatch:
        # 1. Fresh registrators per sample, so one warm start never leaks into the next
        tissue_config = RegistrationConfig.from_dict(self.tissue_registrator_params)
        cell_config = tissue_config.with_overrides(self.cell_registrator_params)

        # 2. Registers the tissue, then replays the same rotations on the cells
        tissue, transforms = untwist(
            data.tissue.data,
            rigid(tissue_config),
            self.window_size,
            self.gap_size,
            self.slices_to_skip,
        )
        cells = replay(data.cells.data, rigid(cell_config), transforms)
        return replace(
            data,
            tissue=replace(data.tissue, data=tissue),
            cells=replace(data.cells, data=cells),
        )

    def validate_input(self, data: SampleBatch) -> None:
        if not isinstance(data.cells, ClearVolume):
            raise TypeError("Cells must be a volume: run regularize first")
        if data.tissue.shape != data.cells.shape:
            raise ValueError(
                f"Tissue shape {data.tissue.shape} does not match cells shape "
                f"{data.cells.shape}"
            )

    def validate_output(self, output: SampleBatch) -> None: ...


# ──────────────────────────────────────────────────────
# 1.1 Subsection: Helper Functions
# ──────────────────────────────────────────────────────
def untwist(
    volume: NDArray, registrator: Registrator, window: int, gap: int, skip: int
) -> tuple[NDArray, dict[int, sitk.Transform]]:
    untwisted = volume.astype(np.float32)
    transforms: dict[int, sitk.Transform] = {}
    optimizer = registrator.config.optimizer

    # Own bar under pypeline's; transient so it disappears once the step ends
    for sl in track(range(skip, volume.shape[0]), "untwist", transient=True):
        fixed = reference(untwisted, sl, window, gap)
        if fixed is None or np.sum(volume[sl]) <= 10:
            continue

        result = registrator.register(fixed, volume[sl])
        untwisted[sl] = result.registered_image
        # Kept by slice number, so skipped slices cannot shift the cells' replay
        transforms[sl] = result.transform

        # Next slice starts from this rotation: the twist changes slowly
        optimizer.initial_parameters = tuple(result.transform.GetParameters())
        optimizer.initial_fixed_parameters = tuple(
            result.transform.GetFixedParameters()
        )

    return untwisted, transforms


def replay(
    volume: NDArray, registrator: Registrator, transforms: dict[int, sitk.Transform]
) -> NDArray:
    """Apply per-slice transforms found on the tissue to a volume on the same grid."""
    replayed = volume.astype(np.float32)
    for sl, transform in transforms.items():
        moved = registrator.apply(volume[sl], replayed[sl], transform, as_array=True)
        replayed[sl] = cast(NDArray, moved)
    return replayed


def reference(untwisted: NDArray, sl: int, window: int, gap: int) -> NDArray | None:
    # Mean of the previous `window` slices (minus `gap`), ignoring nearly empty ones
    end = max(1, sl - gap)
    refs = untwisted[max(0, end - window) : end]
    refs = refs[refs.sum(axis=(1, 2)) > 10]
    return refs.mean(axis=0) if len(refs) else None


def rigid(config: RegistrationConfig) -> Registrator:
    return Registrator(
        strategy=RigidRegistration(), resampler=RegistratorResampler(), config=config
    )
