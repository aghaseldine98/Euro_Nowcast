from __future__ import annotations

"""
Build EA6-targeted weekly mixed-frequency Q/Q nowcast.

This wrapper reuses the main mixed-frequency pipeline and forces
the target to EA6 Core IP with a separate output artifact.
"""

from pathlib import Path

import build_best_weekly_mixedfreq_nowcast as base


# Force EA6-only selection.
base.TARGETS = ["EA6 Core IP"]
base.OUT_PATH = base.ROOT / "output" / "e3_ip_nowcast" / "best_weekly_mixedfreq_nowcast_ea6.json"


def main() -> None:
    base.main()


if __name__ == "__main__":
    main()
