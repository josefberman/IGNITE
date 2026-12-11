#!/usr/bin/env python
"""Architecture 3: 3 MP layers, no shared FC. Site head reads the true reagent id.

Seeded 80% train / 10% val / 10% test split (parent-grouped, reagent-stratified, ``--seed`` default 42).
Writes ``output/arch3/planner.pt``.
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.training.cv_train import main

if __name__ == "__main__":
    raise SystemExit(main(shared_fc=0, conditioning="cascade", out=ROOT / "output" / "arch3"))
