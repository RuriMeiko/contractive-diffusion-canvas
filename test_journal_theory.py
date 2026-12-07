"""Unit tests for journal theoretical invariants (Propositions 1 and 3)."""
import math
import numpy as np

from probe_journal_theory import verify_proposition1_montecarlo


def test_proposition1_zero_violations_and_exact_tightness():
    res = verify_proposition1_montecarlo(n_trials=2_000, seed=42)
    assert res["violations"] == 0
    assert res["valid_kappa_lt_1_trials"] > 500
    tight = res["exact_tightness_b_neg1_rho1"]
    assert abs(tight["kappa"] - math.exp(-1.0)) < 1e-6
    assert tight["abs_gap"] < 1e-12


def test_proposition3_absorbing_vs_reversible_projection():
    """Verify monotonic sc creates permanent false-zero trap while resc unlocks."""
    C_MASK = 10
    target = np.array([1, 1, 0, 1])
    out = np.array([True, True, True, True])

    # Step 1 (k=16): late multi-hop node 3 wrongly predicts 0 with conf=0.99
    conf1 = np.array([0.99, 0.99, 0.99, 0.99])
    pmax1 = np.array([1, 1, 0, 0])

    # Greedy sc locks node 3 to 0 permanently
    c_sc = np.full(4, C_MASK)
    c_sc = np.where((c_sc == C_MASK) & (conf1 > 0.95), pmax1, c_sc)
    assert c_sc[3] == 0

    # Reversible resc also initially sets node 3 to 0
    c_resc = np.where(out, np.where(conf1 > 0.95, pmax1, C_MASK), -1)
    assert c_resc[3] == 0

    # Step 2 (k=32): arriving multi-hop wave flips node 3 to pred=1 (conf=0.98)
    conf2 = np.array([0.99, 0.99, 0.99, 0.98])
    pmax2 = np.array([1, 1, 0, 1])

    c_sc2 = np.where((c_sc == C_MASK) & (conf2 > 0.95), pmax2, c_sc)
    c_resc2 = np.where(out, np.where(conf2 > 0.95, pmax2, C_MASK), -1)

    # Greedy sc remains trapped in absorbing false-zero state; resc recovers exact target
    assert c_sc2[3] == 0 and not np.array_equal(c_sc2, target)
    assert c_resc2[3] == 1 and np.array_equal(c_resc2, target)
