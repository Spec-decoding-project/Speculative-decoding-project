"""Unit tests of the helpers of the speed measurement (nexus/live_speed.py, nexus/live_check.py).

Covers: first_difference (where two outputs first differ), by_position (a decoding's rounds sorted
into groups by how far into the text they are), swap_of (reading a setting's name) and summarize
(tokens per round, time per round and the comparison with plain decoding). All on small hand-made
inputs; no model is run and nothing is timed.

Run:
    python -m pytest tests/test_live_speed.py -q
"""
import pytest

from dflash.redraft import Branches, DraftTree
from nexus.adapt_drafter import GROUPS
from nexus.live_check import first_difference
from nexus.live_speed import by_position, summarize, swap_of

NAMES = [name for name, _, _ in GROUPS]


def table(rounds, tokens, seconds):
    """A decoding's table with all its rounds in the first 2,000 tokens."""
    rows = [[0, 0, 0.0] for _ in GROUPS]
    rows[NAMES.index("0-2k")] = [rounds, tokens, seconds]
    rows[NAMES.index("everything")] = [rounds, tokens, seconds]
    return rows


# ---------------------------------------------------------------- first_difference

@pytest.mark.parametrize("first, second, expected", [
    ([1, 2, 3], [1, 2, 3], None),      # the same
    ([1, 2, 3], [1, 9, 3], 1),         # a different token
    ([1, 2], [1, 2, 3], 2),            # one is the start of the other
    ([], [], None),
])
def test_first_difference(first, second, expected):
    assert first_difference(first, second) == expected


# ---------------------------------------------------------------- by_position

def test_by_position_sorts_rounds_into_groups_by_where_they_start():
    # (tokens into the text, tokens produced, seconds since the start)
    clock = [(100, 5, 0.10), (2500, 3, 0.25), (9000, 4, 0.30)]
    rows = dict(zip(NAMES, by_position(clock)))
    assert rows["0-2k"][:2] == [1, 5] and rows["0-2k"][2] == pytest.approx(0.10)
    assert rows["2k+"][:2] == [2, 7] and rows["2k+"][2] == pytest.approx(0.20)
    assert rows["8k+"][:2] == [1, 4] and rows["8k+"][2] == pytest.approx(0.05)
    assert rows["everything"][:2] == [3, 12] and rows["everything"][2] == pytest.approx(0.30)
    assert rows["16k+"] == [0, 0, 0.0]


def test_by_position_of_no_rounds_is_all_zeros():
    assert by_position([]) == [[0, 0, 0.0] for _ in GROUPS]


# ---------------------------------------------------------------- swap_of

def test_a_plain_setting_has_no_plug_in():
    assert swap_of("plain") == ("plain", None)
    assert swap_of("frozen@off-a") == ("frozen@off-a", None)


def test_swap_and_redraft_settings_give_branches():
    base, plug_in = swap_of("frozen@off-a+swap4t3")
    assert base == "frozen@off-a" and isinstance(plug_in, Branches)
    assert (plug_in.k, plug_in.differ, plug_in.alternative_tail) == (4, "switch", 3)
    base, plug_in = swap_of("plain+redraft2")
    assert base == "plain" and (plug_in.k, plug_in.differ, plug_in.alternative_tail) == (2, "early", None)


def test_a_tree_setting_gives_ddtree_with_its_node_budget():
    base, plug_in = swap_of("plain+tree63")
    assert base == "plain" and isinstance(plug_in, DraftTree) and plug_in.budget == 63


# ---------------------------------------------------------------- summarize

def test_summarize_gives_rates_and_the_gain_over_plain():
    records = [{"settings": {
        "plain": {"table": table(10, 50, 1.0), "differs_from_plain_at": None},
        "plain+tree63": {"table": table(8, 56, 0.8), "differs_from_plain_at": None},
    }}]
    out = summarize(records, ["plain", "plain+tree63"])
    plain, tree = out["plain"]["everything"], out["plain+tree63"]["everything"]
    assert plain["tokens_per_round"] == pytest.approx(5.0) and plain["ms_per_round"] == pytest.approx(100.0)
    assert tree["tokens_per_round"] == pytest.approx(7.0) and tree["tokens_per_second"] == pytest.approx(70.0)
    assert tree["more_tokens_per_round_than_plain"] == pytest.approx(7.0 / 5.0 - 1)
    assert tree["more_tokens_per_second_than_plain"] == pytest.approx(70.0 / 50.0 - 1)
    assert plain["more_tokens_per_second_than_plain"] == pytest.approx(0.0)
    assert "16k+" not in tree                                  # a group with no rounds is left out


def test_summarize_adds_up_answers_and_counts_those_with_plains_tokens():
    records = [
        {"settings": {"plain": {"table": table(10, 50, 1.0), "differs_from_plain_at": None},
                      "x": {"table": table(5, 50, 0.5), "differs_from_plain_at": None}}},
        {"settings": {"plain": {"table": table(10, 30, 1.0), "differs_from_plain_at": None},
                      "x": {"table": table(5, 30, 1.5), "differs_from_plain_at": 17}}},
    ]
    out = summarize(records, ["plain", "x"])
    assert out["x"]["everything"]["rounds"] == 10
    assert out["x"]["everything"]["tokens_per_round"] == pytest.approx(8.0)
    assert out["x"]["everything"]["more_tokens_per_second_than_plain"] == pytest.approx((80 / 2.0) / (80 / 2.0) - 1)
    assert out["x"]["answers_with_the_plain_drafters_tokens"] == 1
    assert out["plain"]["answers_with_the_plain_drafters_tokens"] == 2


def test_summarize_compares_only_on_answers_both_settings_have():
    records = [
        {"settings": {"plain": {"table": table(10, 50, 1.0), "differs_from_plain_at": None},
                      "x": {"table": table(10, 60, 1.0), "differs_from_plain_at": None}}},
        {"settings": {"plain": {"table": table(10, 10, 1.0), "differs_from_plain_at": None}}},     # x did not run here
    ]
    out = summarize(records, ["plain", "x"])
    assert out["x"]["everything"]["more_tokens_per_round_than_plain"] == pytest.approx(6.0 / 5.0 - 1)
