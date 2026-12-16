"""Unit tests of the counts of which token follows which (dflash/follow.py: FollowCounts).

Covers: what count() counts on a small hand-made text, the two estimates (after_one, after_two)
against values worked out by hand, that the estimates are probabilities, lift and its clipping,
and that the one-lookup version for a whole tree (lift_of_places) agrees with lift.

Run:
    python -m pytest tests/test_follow.py -q
"""
import math

import torch

from dflash.follow import FollowCounts

VOCABULARY = 5
TEXT = [1, 2, 3, 2, 3]        # counted from position 2 on: (1,2)->3, (2,3)->2, (3,2)->3


def counts(**more):
    return FollowCounts.count([(TEXT, 2)], VOCABULARY, **{"strength": 1.0, **more})


def test_count_counts_every_token_with_the_two_before_it():
    table = counts()
    assert table.sizes() == {"tokens_counted": 3, "different_pairs": 2, "different_triples": 3}
    assert table.before_one.tolist() == [0.0, 0.0, 2.0, 1.0, 0.0]        # how often each token had a token after it


def test_count_reaches_back_before_the_start_and_skips_short_texts():
    early = FollowCounts.count([(TEXT, 0)], VOCABULARY)                  # a start before 2 is taken as 2
    assert early.sizes() == counts().sizes()
    nothing = FollowCounts.count([([1, 2], 2), ([], 0)], VOCABULARY)     # nothing after the start: nothing counted
    assert nothing.sizes() == {"tokens_counted": 0, "different_pairs": 0, "different_triples": 0}


def test_anywhere_is_a_probability_with_no_zero():
    table = counts()
    # tokens counted: 3, 2, 3 -> [0, 0, 1, 2, 0], each counted once more, over 3 + 5
    assert torch.allclose(table.anywhere, torch.tensor([1.0, 1.0, 2.0, 3.0, 1.0]) / 8.0)
    assert math.isclose(float(table.anywhere.sum()), 1.0, rel_tol=1e-6)


def test_after_one_by_hand():
    table = counts()
    b, c = torch.tensor(2), torch.tensor(3)
    # (2,3) was seen twice, 2 had a token after it twice, strength 1: (2 + 3/8) / (2 + 1)
    assert math.isclose(float(table.after_one(b, c)), (2 + 3 / 8) / 3, rel_tol=1e-6)
    # a pair never seen falls back to how likely the token is anywhere: (0 + 1/8) / (2 + 1)
    assert math.isclose(float(table.after_one(b, torch.tensor(4))), (1 / 8) / 3, rel_tol=1e-6)


def test_after_two_by_hand():
    table = counts()
    a, b, c = torch.tensor(1), torch.tensor(2), torch.tensor(3)
    after_one = (2 + 3 / 8) / 3
    # (1,2,3) was seen once and (1,2) had a token after it once: (1 + after_one) / (1 + 1)
    assert math.isclose(float(table.after_two(a, b, c)), (1 + after_one) / 2, rel_tol=1e-6)
    # two tokens never seen together: only the estimate after one token is left
    assert math.isclose(float(table.after_two(torch.tensor(4), b, c)), after_one, rel_tol=1e-6)


def test_the_estimates_are_probabilities():
    table = counts()
    every = torch.arange(VOCABULARY)
    for b in range(VOCABULARY):
        assert math.isclose(float(table.after_one(torch.tensor(b), every).sum()), 1.0, rel_tol=1e-5)
        for a in range(VOCABULARY):
            total = table.after_two(torch.tensor(a), torch.tensor(b), every).sum()
            assert math.isclose(float(total), 1.0, rel_tol=1e-5)


def test_lift_is_positive_for_what_was_seen_and_negative_for_what_was_not():
    table = counts()
    a, b = torch.tensor(1), torch.tensor(2)
    seen, unseen = table.lift(a, b, torch.tensor(3)), table.lift(a, b, torch.tensor(4))
    assert float(seen) > 0 > float(unseen)
    expected = math.log(((1 + (2 + 3 / 8) / 3) / 2) / (3 / 8))
    assert math.isclose(float(seen), expected, rel_tol=1e-5)


def test_lift_is_clipped():
    table = counts(clip=0.1)
    lifts = table.lift(torch.tensor(1), torch.tensor(2), torch.arange(VOCABULARY))
    assert float(lifts.max()) <= 0.1 + 1e-6 and float(lifts.min()) >= -0.1 - 1e-6
    assert math.isclose(float(lifts[3]), 0.1, rel_tol=1e-5)


def test_lift_broadcasts_its_arguments():
    table = counts()
    a = torch.tensor([[1], [3]])            # [2, 1]
    c = torch.tensor([2, 3, 4])             # [3]
    out = table.lift(a, torch.tensor(2), c)
    assert out.shape == (2, 3)
    assert math.isclose(float(out[0, 1]), float(table.lift(torch.tensor(1), torch.tensor(2), torch.tensor(3))), rel_tol=1e-6)


def test_lift_of_places_agrees_with_lift():
    torch.manual_seed(0)
    text = torch.randint(0, VOCABULARY, (200,)).tolist()
    table = FollowCounts.count([(text, 2)], VOCABULARY)
    a = torch.randint(0, VOCABULARY, (3, 2, 1, 1))
    b = torch.randint(0, VOCABULARY, (3, 1, 4, 1))
    c = torch.randint(0, VOCABULARY, (3, 1, 1, 5))
    together = table.lift_of_places(a, b, c)
    assert together.shape == (3, 2, 4, 5)
    assert torch.allclose(together, table.lift(a, b, c), atol=1e-5)


def test_lift_of_places_without_any_counts_falls_back_to_lift():
    empty = FollowCounts.count([], VOCABULARY)
    a, b, c = torch.zeros(1, 1, 1, 1, dtype=torch.long), torch.ones(1, 1, 1, 1, dtype=torch.long), torch.arange(3).view(1, 1, 1, 3)
    assert torch.allclose(empty.lift_of_places(a, b, c), torch.zeros(1, 1, 1, 3), atol=1e-6)    # nothing known: no lift


def test_to_moves_the_tables_and_returns_the_same_object():
    table = counts()
    assert table.to("cpu") is table
    assert table.pair_keys.device.type == "cpu"
