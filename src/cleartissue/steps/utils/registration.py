# ================================================================
# 0. Section: IMPORTS
# ================================================================
import numpy as np
import SimpleITK as sitk

from numpy.typing import NDArray

from ...registration import Registrator, RegistrationConfig, RegistratorResampler
from ...registration.strategies import RegistratorStrategy


# ================================================================
# 1. Section: REGISTRATION
# ================================================================
def registrator(
    strategy: RegistratorStrategy, config: RegistrationConfig
) -> Registrator:
    return Registrator(
        strategy=strategy, resampler=RegistratorResampler(), config=config
    )


def to_image(array: NDArray) -> sitk.Image:
    return sitk.GetImageFromArray(array.astype(np.float32))
