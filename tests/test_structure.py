"""Small instances of the combinatorial facts behind Theorems A and C."""
import pytest

from dante import count
from dante.virgil import expansion, ownership


@pytest.mark.parametrize("k", [1, 2, 3])
def test_ownership_euler_characteristic(k):
    dims, chi, basis = ownership.euler_check(k)
    assert chi == basis
    # degree zero: single-ownership diagrams = k! times the directional index count
    from math import factorial
    assert dims[0] == factorial(k) * sum((q + 2) ** p * (p + 2) ** q for p in range(k + 1) for q in [k - p])


@pytest.mark.parametrize("d,k,n", [(2, 1, 1), (2, 2, 1), (2, 2, 2), (2, 3, 1), (3, 1, 1), (3, 2, 1)])
def test_first_derivatives_span(d, k, n):
    """Order-1 arrangement integrals span the corner algebra (Theorem A(i); d=3 scalar data)."""
    rank, dim = expansion.expansion_rank(d, k, 1, n)
    assert rank == dim == count(d, k, n)


def test_first_derivatives_fail_for_two_channels_in_dimension_three():
    """Sharpness (Theorem A(ii)): exactly one dimension is missing at d=3, k=2, n=2."""
    rank, dim = expansion.expansion_rank(3, 2, 1, 2)
    assert (rank, dim) == (219, 220)
    assert expansion.expansion_rank(3, 2, 2, 2) == (220, 220)
