"""Our graph encoder against the jvstokes/catan observation, feature by feature, in lockstep
(tools/feature_diff.py). Skipped unless their built library is available (CATAN_DCOG_LIB, or
<CATAN_THEIRS>/engine/libcatan.so).

Pins the known differences (notes/feature-diff.md): any other mapped feature that starts to
differ fails the test, and so does a known one that stops differing (update the notes then).
"""

import importlib.util
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

# Mapped features known to differ, and why (notes/feature-diff.md).
KNOWN = {
    "glob.last_roll",        # theirs keeps the previous turn's roll until the next roll
    "glob.setup_step",       # ours: 8 setup steps in a 4-wide block (overflows); theirs: 4 rounds
    "glob.i_roll_next",      # ours: seat 1 told it rolls next during setup
    "glob.free_roads",       # theirs: stale count after road building ends early
}
MAY_DIFFER = {               # rare: the belief's extra condition (op VP at their last turn end)
    "glob.op_dev_exp", "glob.draw_odds", "glob.op_vp_exp", "glob.op_near (win_in1/2)",
}


def load_tool():
    spec = importlib.util.spec_from_file_location("feature_diff", ROOT / "tools" / "feature_diff.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_graph_features_match_the_reference_encoder():
    tool = load_tool()
    lib = os.environ.get("CATAN_DCOG_LIB", str(tool.THEIRS_ROOT / "engine" / "libcatan.so"))
    if not Path(lib).exists():
        pytest.skip("reference library not available (CATAN_DCOG_LIB / CATAN_THEIRS)")
    n = int(os.environ.get("CATAN_FEATURE_DIFF_POSITIONS", "3000"))
    out = tool.run(lib, n, first_seed=1, keep_prob=0.12, k_examples=1, log=lambda *_: None)
    assert out["positions"] == n
    cov = out["coverage"]
    for tag in ("phase:SETUP", "phase:ROLL", "phase:MAIN", "phase:DISCARD", "phase:MOVE_ROBBER",
                "phase:ROAD_BUILDING", "seat:0", "seat:1", "stage:late"):
        assert cov.get(tag, 0) > 0, tag
    differing = {k for k, s in out["stats"].items() if s["differ"]}
    assert differing - KNOWN - MAY_DIFFER == set(), out["stats"]
    assert KNOWN <= differing, KNOWN - differing
    # The setup-step and roller mismatches are exactly where expected.
    assert set(out["stats"]["glob.i_roll_next"]["by_tag"]) <= {"phase:SETUP", "stage:setup", "seat:1"}
    assert set(out["stats"]["glob.setup_step"]["by_tag"]) <= {"phase:SETUP", "stage:setup",
                                                              "seat:0", "seat:1"}
