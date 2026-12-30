"""Pytest integration for machine-checked SymPy symbolic proofs of Theorems 1-4."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "proofs"))
from verify_theorems_symbolic import (  # noqa: E402
    prove_theorem1_symbolic,
    prove_theorem2_symbolic,
    prove_theorem3_and_4_symbolic,
)


def test_symbolic_proof_theorem1() -> None:
    res = prove_theorem1_symbolic()
    assert all(res.values())


def test_symbolic_proof_theorem2() -> None:
    res = prove_theorem2_symbolic()
    assert all(res.values())


def test_symbolic_proof_theorems_3_and_4() -> None:
    res = prove_theorem3_and_4_symbolic()
    assert all(res.values())
