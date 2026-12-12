"""実測前に固定する分割・比較・評価予算。"""
from pathlib import Path

from experiments.route9_refine.run import SOURCE

PREVIOUS = SOURCE.parent / "route9_joint_20261210"
RELEASE = PREVIOUS / "selected.json"
BASE_SHA = "bcf0dfe7a5772224fa14e20dc4465d7726d91647d4d661cdc1a002e71dbb3f97"
TRAIN_STATES = (
    (0, 1.5),
    (0, 2.5),
    (1, 1.75),
    (1, 2.0),
    (2, 2.25),
    (2, 3.0),
    (3, 1.75),
    (3, 3.0),
    (4, 3.0),
    (6, 2.5),
    (8, 2.0),
    (10, 4.0),
)
EXTENSION_STATES = (
    (4, 2.25),
    (6, 3.0),
    (8, 1.5),
    (10, 2.0),
    (5, 3.0),
    (7, 3.0),
    (9, 2.5),
    (11, 3.0),
)
DEVELOPMENT_FRAMES = (12, 13, 14, 15)
SHORT_UPDATES = 40
TRAIN_MEASUREMENTS_PER_STATE = 12
EXTENSION_MEASUREMENTS_PER_STATE = 8
TRAIN_ACTUAL_BUDGET = 190
VALIDATION_ACTUAL_BUDGET = 260
EXTENSION_ACTUAL_BUDGET = 108
NOMINAL_FINE = 1.5

TRIALS = (
    ("01_huber", 938, "huber", "coarse", 0.0),
    ("02_huber_seed", 1717, "huber", "coarse", 0.0),
    ("03_pair", 938, "pair", "coarse", 0.0),
    ("04_pair_seed", 1717, "pair", "coarse", 0.0),
    ("05_policy", 938, "policy", "coarse", 0.0),
    ("06_policy_seed", 1717, "policy", "coarse", 0.0),
    ("07_pareto", 938, "pair", "coarse", 0.20),
    ("08_fine", 938, "pair", "fine", 0.10),
    ("09_add", 938, "pair", "add", 0.10),
    ("10_wide", 938, "pair", "wide", 0.10),
)
