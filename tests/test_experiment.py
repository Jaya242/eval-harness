import os
import subprocess
import sys

import pytest

from evalharness.experiment import derive_seed, new_seed, validate_seed


def test_derive_seed_is_deterministic():
    assert derive_seed(7, "evaluator", "run") == derive_seed(7, "evaluator", "run")


def test_derive_seed_separates_purposes_and_seeds():
    base = derive_seed(7, "evaluator", "run")
    assert derive_seed(7, "evaluator", "calibration") != base
    assert derive_seed(8, "evaluator", "run") != base
    assert derive_seed(7, "evaluator") != base


def test_derive_seed_parts_are_unambiguous():
    assert derive_seed(1, "ab", "c") != derive_seed(1, "a", "bc")
    assert derive_seed(1, "a", "") != derive_seed(1, "a")


def test_derive_seed_golden_values():
    # Pinned so an accidental change to the derivation (which would silently
    # invalidate every recorded seed) fails loudly.
    assert derive_seed(0) == 9350785455086540953
    assert derive_seed(42, "evaluator", "run") == 11068653884620829505
    assert derive_seed(42, "perturbation", "a1", "paraphrase") == 769908536986083246


@pytest.mark.parametrize("bad", [-1, 1.5, "7", None, True])
def test_seed_must_be_non_negative_int(bad):
    with pytest.raises(ValueError, match="non-negative integer"):
        validate_seed(bad)
    with pytest.raises(ValueError, match="non-negative integer"):
        derive_seed(bad, "x")


def test_new_seed_is_valid():
    assert validate_seed(new_seed()) >= 0


def test_derive_seed_is_stable_across_processes():
    code = "from evalharness.experiment import derive_seed; print(derive_seed(42, 'perturbation', 'a1', 'paraphrase'))"
    outputs = set()
    for hash_seed in ("1", "2", "random"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        outputs.add(proc.stdout.strip())
    assert outputs == {str(derive_seed(42, "perturbation", "a1", "paraphrase"))}
