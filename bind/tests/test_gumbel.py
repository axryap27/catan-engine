"""The Gumbel root through the bindings: halving_schedule, gumbel_root and GraphPlayer's search,
the first two against the jvstokes/catan engine's own functions (halving_schedule, gumbel_sigma)
compiled from its source: skipped unless CATAN_DCOG_SRC names its engine/catan.cpp."""

import ctypes
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import catan_engine as ce

SHIM = r"""
#include "%s"
extern "C" __attribute__((visibility("default"))) int shim_schedule(int m, int sims, int32_t* out) {
  std::vector<int32_t> seq;
  std::vector<uint8_t> wait;
  halving_schedule(m, sims, seq, wait);
  std::copy(seq.begin(), seq.end(), out);
  return (int)seq.size();
}
extern "C" __attribute__((visibility("default"))) void shim_sigma(
    int n, const double* prior, const int* visits, const double* q, double value, double* out) {
  static Search s;
  s.nroot = n;
  s.root_value = value;
  std::copy(prior, prior + n, s.root_prior);
  gumbel_sigma(s, SearchCfg(), visits, q, out);
}
"""


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    src = os.environ.get("CATAN_DCOG_SRC")
    if not src or not Path(src).exists():
        pytest.skip("reference engine source not available (CATAN_DCOG_SRC)")
    d = tmp_path_factory.mktemp("gumbel_ref")
    (d / "shim.cpp").write_text(SHIM % Path(src).resolve())
    lib = d / "shim.so"
    # This process's architecture: under a Rosetta parent (an x86-64 ctest) clang would pick x86-64.
    arch = ["-arch", platform.machine()] if sys.platform == "darwin" else []
    subprocess.run([os.environ.get("CXX", "c++"), *arch, "-std=c++17", "-O1", "-w", "-shared", "-fPIC",
                    "-pthread", str(d / "shim.cpp"), "-o", str(lib)],
                   check=True, capture_output=True, timeout=600)
    return ctypes.CDLL(str(lib))


def test_schedule_matches_the_reference(reference):
    for m in (1, 2, 3, 5, 8, 11, 16, 30):
        for sims in (1, 7, 16, 64, 100, 256, 2048):
            out = np.zeros(sims, np.int32)
            assert reference.shim_schedule(m, sims, out.ctypes.data_as(ctypes.c_void_p)) == sims
            assert ce.halving_schedule(m, sims) == out.tolist(), (m, sims)


def test_sigma_matches_the_reference_on_either_value_scale(reference):
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(2, 40))
        prior = rng.dirichlet(np.full(n, 0.3))
        visits = (rng.integers(0, 6, n) * (rng.random(n) < 0.6)).astype(np.int32)
        q, value = rng.random(n), float(rng.random())
        out = np.zeros(n)
        ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p)  # noqa: E731
        wide = 2 * q - 1
        reference.shim_sigma(n, ptr(prior), ptr(visits), ptr(wide), ctypes.c_double(2 * value - 1), ptr(out))
        _, sigma = ce.gumbel_root(prior, visits, q, value)
        np.testing.assert_allclose(sigma, out, atol=1e-6)


def test_gumbel_functions_check_their_arguments():
    with pytest.raises(ValueError):
        ce.halving_schedule(0, 4)
    with pytest.raises(ValueError):
        ce.gumbel_root([0.5, 0.5], [1], [0.1, 0.2], 0.5)
    with pytest.raises(ValueError):
        ce.gumbel_root([], [], [], 0.5)
