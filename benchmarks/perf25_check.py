"""Fresh-process validation after the profile is frozen."""

import sys
from pathlib import Path

from perf22 import run

if __name__ == "__main__":
    case = sys.argv[2]
    engines = sys.argv[3:]
    schedule = (
        (5, 4, 200) if len(engines) > 1 else (1, 1, 7) if case == "mzi" else (1, 4, 200)
    )
    run(Path(sys.argv[1]), case, engines, schedule=schedule)
