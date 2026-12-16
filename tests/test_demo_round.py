"""Unit tests of the helpers of the demonstration script (nexus/demo_round.py).

Covers: leading (how many of a draft's tokens the target accepts, in order) and Spy (the wrapper
that records what a second drafter was given and what it returned, without changing either).
No model is run: the second drafter here is a stub.

Run:
    python -m pytest tests/test_demo_round.py -q
"""
from types import SimpleNamespace

import pytest
import torch

from nexus.demo_round import Spy, leading


# ---------------------------------------------------------------- leading

@pytest.mark.parametrize("row, truth, expected", [
    ([7, 1, 2, 3], [1, 2, 3, 4], 3),      # every draft token is what the target writes
    ([7, 1, 9, 3], [1, 2, 3, 4], 1),      # the second draft token is wrong: only the first counts
    ([7, 9, 2, 3], [1, 2, 3, 4], 0),      # wrong at once
    ([7, 1, 2, 3], [1, 2], 2),            # the target's text ends first
    ([7], [1, 2], 0),                     # a row with only the block's first token
    ([7, 1, 2], [], 0),
])
def test_leading_counts_accepted_tokens_after_the_rows_first_token(row, truth, expected):
    assert leading(row, truth) == expected


def test_a_right_token_after_a_wrong_one_does_not_count():
    assert leading([7, 1, 9, 3, 4], [1, 2, 3, 4]) == 1


# ---------------------------------------------------------------- Spy

class Stub:
    """A second drafter that returns fixed rows and counts its calls."""

    def __init__(self, rows):
        self.rows, self.calls, self.alternative_tail = rows, 0, 3

    def start(self, drafter):
        self.started_with = drafter

    def __call__(self, s):
        self.calls += 1
        return self.rows


def a_round(start=12):
    logits = torch.tensor([[[0.75, 0.25], [0.4, 0.6]]]).log()      # confidences 0.75 and 0.6
    return SimpleNamespace(start=start, block_ids=torch.tensor([[5, 0, 1]]), draft_logits=logits)


def test_spy_returns_what_the_second_drafter_returns_and_records_the_round():
    rows = torch.tensor([[5, 1, 1], [5, 0, 0]])
    inner = Stub(rows)
    spy = Spy(inner)
    assert spy(a_round()) is rows and inner.calls == 1
    assert spy.rounds == [{"start": 12, "chain": [5, 0, 1], "rows": [[5, 1, 1], [5, 0, 0]], "confidence": [0.75, 0.6]}]


def test_spy_records_a_round_in_which_nothing_was_written():
    spy = Spy(Stub(None))
    assert spy(a_round()) is None
    assert spy.rounds[0]["rows"] is None


def test_spy_passes_attributes_through_in_both_directions():
    inner = Stub(None)
    spy = Spy(inner)
    assert spy.alternative_tail == 3                 # read from the second drafter
    spy.round_timers = {"second": 0.0}               # set on the second drafter, not on the spy
    assert inner.round_timers == {"second": 0.0}
    spy.start("drafter")
    assert inner.started_with == "drafter"


def test_spy_keeps_every_round_in_order():
    spy = Spy(Stub(None))
    for start in (3, 9, 20):
        spy(a_round(start))
    assert [record["start"] for record in spy.rounds] == [3, 9, 20]
