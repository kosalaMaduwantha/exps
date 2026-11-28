"""Stage 0: rebuild the shared panel and features from intermediate datasets.

Run from the repository root:

    python scripts/preprocess_data.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_lib.preprocessing import load_config, preprocess


def main() -> None:
    """Validate the intermediate data and write the processed datasets."""
    argparse.ArgumentParser(description=__doc__).parse_args()
    panel, _, _, _ = preprocess(load_config())
    print(
        f"Prepared {len(panel)} weekday slots; {panel.y.notna().sum()} observed targets."
    )


if __name__ == "__main__":
    main()
