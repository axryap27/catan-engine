"""The dcog1v1 variant against the jvstokes/catan reference engine (tools/dcog_diff.py).

Skipped unless the reference is available: set CATAN_DCOG_LIB to its built library, or
CATAN_DCOG_SRC to its engine/catan.cpp (built once into build/dcog-ref). CATAN_DCOG_GAMES sets
the number of games (default 90). The full run is the script itself, e.g.
  PYTHONPATH=build/python/bind python tools/dcog_diff.py --src <catan>/engine/catan.cpp --games 10000
"""

import importlib.util
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load_tool():
    spec = importlib.util.spec_from_file_location("dcog_diff", ROOT / "tools" / "dcog_diff.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_dcog_variant_matches_the_reference_engine():
    tool = load_tool()
    lib = tool.find_library(None, None, str(ROOT / "build" / "dcog-ref"))
    if lib is None:
        pytest.skip("reference engine not available (CATAN_DCOG_LIB / CATAN_DCOG_SRC)")
    games = int(os.environ.get("CATAN_DCOG_GAMES", "90"))
    out = tool.run(lib, games, first_seed=1, workers=1)
    s = out["stats"]
    assert out["mismatches"] == []
    assert s["games"] == games
    assert s["won"] > 0 and s["capped"] > 0  # both endings were compared
    assert s["chance_checks"] > 0 and s["legal_checks"] > 1000
