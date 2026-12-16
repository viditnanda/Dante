import itertools
import random
from math import factorial

import pytest

from dante import Config, configs, count


@pytest.mark.parametrize("d,kmax", [(1, 6), (2, 5), (3, 3), (4, 2)])
def test_enumeration_matches_closed_formula(d, kmax):
    for k in range(kmax + 1):
        assert sum(1 for _ in configs(d, k)) == count(d, k)


def test_known_values():
    assert [count(2, k) for k in range(7)] == [1, 3, 9, 32, 139, 729, 4515]
    assert [count(3, k) for k in range(4)] == [1, 7, 55, 624]
    assert count(2, 3, 2) == 32 * 8
    assert sum(1 for _ in configs(2, 3, 2)) == count(2, 3, 2)


@pytest.mark.parametrize("d,k", [(2, 4), (3, 3)])
def test_perfect_family(d, k):
    assert sum(1 for _ in configs(d, k, family="perfect")) == factorial(k) ** (d - 1)


def test_enumeration_has_no_repeats():
    seen = list(configs(3, 3))
    assert len(seen) == len(set(seen))


def test_canonical_form_is_relabelling_invariant():
    rnd = random.Random(1)
    for cfg in itertools.islice(configs(3, 4, 2), 0, None, 97):
        words = ["".join("pqrstuvw"[i] for i in o) for o in cfg.orders]
        chans = {"pqrstuvw"[i]: ch for i, ch in enumerate(cfg.channels)}
        perm = list("pqrstuvw")
        rnd.shuffle(perm)
        tr = str.maketrans("pqrstuvw", "".join(perm))
        relabelled = Config([w.translate(tr) for w in words], {k.translate(tr): v for k, v in chans.items()})
        assert relabelled == cfg
        assert hash(relabelled) == hash(cfg)


def test_parse_and_str_roundtrip():
    for cfg in configs(2, 3, 2):
        assert Config.parse(str(cfg)) == cfg
    assert str(Config(["ac", "bc"])) == "ab|cb"
    assert str(Config(["abcd", "bdac"])) == "abcd|bdac"


def test_perfect_matchings_read_as_permutations():
    # horizontal word is alphabetical; vertical word lists points by vertical rank
    cfg = Config(["abcd", "cadb"])
    assert cfg.orders[0] == (0, 1, 2, 3)
    assert cfg.is_perfect()


def test_validation():
    with pytest.raises(ValueError):
        Config(["aa", "a"])
    with pytest.raises(ValueError):
        Config(["a", "b"], {"z": 1})
    with pytest.raises(ValueError):
        Config.from_points(2, [((0, -1), 0), ((0, 0), 0)])
    with pytest.raises(ValueError):
        Config.from_points(2, [((-1, -1), 0)])


def test_basic_data():
    cfg = Config(["ac", "bc"], {"b": 1})
    assert cfg.degree == 3 and cfg.d == 2
    assert cfg.lengths == (2, 2)
    assert sorted(cfg.active_sets) == [(0,), (0, 1), (1,)]
    assert Config.empty(3).degree == 0
