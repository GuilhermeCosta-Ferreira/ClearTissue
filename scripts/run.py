# ================================================================
# 0. Section: IMPORTS
# ================================================================
import sys
import nrstyle
import matplotlib

from pathlib import Path
from pypeline import Pypeline

matplotlib.use("QtAgg")


# ================================================================
# 1. Section: INPUTS
# ================================================================
PROTOCOL_NAME: Path = Path(sys.argv[1])


# ================================================================
# 2. Section: MAIN
# ================================================================
if __name__ == "__main__":
    project = Pypeline(
        path = PROTOCOL_NAME,
        packages=["cleartissue"],
    )
    project.run()
