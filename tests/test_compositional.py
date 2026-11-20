"""Tests for compositional (factorized) roles."""

from self_organized_codes.compositional import compositional_metrics


def test_product_keeps_all_roles_and_positive_distance():
    """With low noise a 2x2 factorization keeps all 4 roles with a positive minimum distance."""
    r = compositional_metrics(n=12, m=2, k=2, noise=0.02, base={"decay": 0.01, "ticks": 3000}, seed=0)
    assert r["R"] == 4
    assert r["block_len"] == 6
    assert r["roles_full"] is True
    assert r["roles_covered"] == 4
    assert r["d_top"] is not None and r["d_top"] >= 1


def test_larger_factorization_covers_exponential_role_set():
    """m=4 over k=2 gives R=16 roles in blocks of length 3, all kept at low noise."""
    r = compositional_metrics(n=12, m=4, k=2, noise=0.02, base={"decay": 0.01, "ticks": 3000}, seed=1)
    assert r["R"] == 16 and r["block_len"] == 3
    assert r["roles_full"] is True and r["roles_covered"] == 16
