"""Run corrected Model B validation search or evaluate its frozen selection."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from experiments.model_b_search import main

if __name__ == "__main__":
    main()
