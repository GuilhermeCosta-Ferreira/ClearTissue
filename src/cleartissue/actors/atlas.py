# ================================================================
# 0. Section: IMPORTS
# ================================================================
import pandas as pd

from typing import Self
from numpy.typing import NDArray
from dataclasses import dataclass
from brainglobe_atlasapi import BrainGlobeAtlas
from brainglobe_atlasapi.atlas_name import AtlasName

from .clear_data import ClearData


# ================================================================
# 1. Section: Functions
# ================================================================
@dataclass
class Atlas(ClearData):
    hemisphere: NDArray
    look_up: pd.DataFrame
    tissue_template: NDArray
    confidence: NDArray | None = None

    @classmethod
    def from_name(
        cls,
        name: AtlasName,
        unit: tuple[str, str, str] = ("um", "um", "um"),
    ) -> Self:
        atlas = BrainGlobeAtlas(name)

        return cls(
            data=atlas.annotation,
            hemisphere=atlas.hemispheres,
            look_up=atlas.lookup_df,
            tissue_template=atlas.reference,
            resolution=atlas.resolution,
            unit=unit,
            orientation=atlas.orientation,
        )
