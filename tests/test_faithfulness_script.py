# Tests the window selection of scripts/faithfulness.py (lookback must stay inside test split).
# Run: .\.venv\Scripts\python.exe -m pytest tests/test_faithfulness_script.py -q
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("faith", Path(__file__).parents[1] / "scripts/faithfulness.py")
faith = importlib.util.module_from_spec(spec)
spec.loader.exec_module(faith)


def test_window_ends_stay_inside_test_split() -> None:
    split = np.array(["train"] * 50 + ["val"] * 20 + ["test"] * 40)
    ends = faith.test_window_ends(split, lookback=10, n=5)
    assert ends.min() - 10 >= 70  # first input step is a test step
    assert ends.max() <= len(split)
