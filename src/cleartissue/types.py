# ================================================================
# 0. Section: IMPORTS
# ================================================================
from typing import Literal
from collections.abc import Callable



# ================================================================
# 1. Section: Registration
# ================================================================
Direction = Literal["horizontal", "vertical"]
Layer = Callable[[int], None]
