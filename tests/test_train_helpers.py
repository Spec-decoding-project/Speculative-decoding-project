"""Unit tests of the small helpers of the training and measuring scripts.

Covers, each on hand-made inputs with no model run:
  - nexus/train_second.py: _right (how many tokens are right from the first one on);
  - nexus/train_every.py: _sees (which entries each block may read when several blocks run as one
    sequence), _positions, halves;
  - nexus/redraft_long.py: measured (a time between the text lengths it was measured at) and
    parse_setting (reading a setting's name);
  - nexus/fit_gate.py: split_of (which part of the data an answer belongs to).
The training steps themselves (TeachSecond, TeachEvery) are tested in tests/test_restart.py.

Run:
    python -m pytest tests/test_train_helpers.py -q
"""
import pytest
import torch

from dflash.sharp import QueryScale
from nexus.fit_gate import split_of
from nexus.redraft_long import MEASURED_AT, measured, parse_setting
from nexus.train_every import _positions, _sees, halves
from nexus.train_second import _right


def logits_for(tokens, vocabulary=6):
    """Logits whose best token at each place is the given one."""
    return torch.nn.functional.one_hot(torch.tensor(tokens), vocabulary).float()


# ---------------------------------------------------------------- train_second._right

@pytest.mark.parametrize("written, answer, expected", [
    ([1, 2, 3, 4], [1, 2, 3, 4], 4),
    ([1, 2, 5, 4], [1, 2, 3, 4], 2),      # a right token after a wrong one does not count
    ([5, 2, 3, 4], [1, 2, 3, 4], 0),
])
def test_right_counts_tokens_right_from_the_first_one_on(written, answer, expected):
    assert _right(logits_for(written), torch.tensor(answer)) == expected


# ---------------------------------------------------------------- train_every._sees, _positions, halves

def test_sees_gives_each_block_its_part_of_the_context_and_of_itself():
    sees = _sees(context=4, begins=torch.tensor([2, 4]), spans=torch.tensor([1, 3]), width=3)
    assert sees.shape == (2 * 3, 4 + 2 * 3)
    first, second = sees[0].tolist(), sees[3].tolist()
    #                context          block 0              block 1
    assert first == [True, True, False, False, True, False, False, False, False, False]
    assert second == [True, True, True, True, False, False, False, True, True, True]
    assert torch.equal(sees[0], sees[1]) and torch.equal(sees[1], sees[2])     # every place of a block sees the same
    assert not sees[:3, 7:].any() and not sees[3:, 4:7].any()                 # no block sees another block


def test_positions_are_the_contexts_then_each_blocks_own():
    positions = _positions(low=10, high=13, starts=torch.tensor([13, 20]), width=3)
    assert positions.tolist() == [[10, 11, 12, 13, 14, 15, 20, 21, 22]]


def test_halves_depend_only_on_the_prompt():
    answers = [
        (None, None, torch.tensor([1, 2, 9, 9]), 2),      # the prompt is the first 2 tokens: 1 + 2 is odd
        (None, None, torch.tensor([1, 3, 8]), 2),         # 1 + 3 is even
        (None, None, torch.tensor([1, 2, 0, 0, 0]), 2),   # the same prompt as the first, another answer
    ]
    assert halves(answers) == [1, 0, 1]


# ---------------------------------------------------------------- redraft_long.measured, parse_setting

def test_measured_is_a_straight_line_between_the_measured_lengths():
    table = (10.0, 20.0, 40.0, 40.0, 40.0, 40.0, 100.0)
    assert len(table) == len(MEASURED_AT)
    assert measured(table, 1000) == 10.0 and measured(table, 2000) == 20.0
    assert measured(table, 1500) == pytest.approx(15.0)
    assert measured(table, 3000) == pytest.approx(30.0)


def test_measured_does_not_go_beyond_the_ends():
    table = (10.0, 20.0, 40.0, 40.0, 40.0, 40.0, 100.0)
    assert measured(table, 5) == 10.0
    assert measured(table, 10 ** 6) == 100.0


def test_parse_setting_reads_the_method_and_its_extras():
    assert parse_setting("tree63") == {"method": "tree63", "sharpen": None, "fixed": ""}
    both = parse_setting("warm+fixed@off-a+sharp")
    assert both["method"] == "warm" and both["fixed"] == "off-a" and isinstance(both["sharpen"], QueryScale)


@pytest.mark.parametrize("setting", ["warm+unknown", "warm+fixed@", "warm+"])
def test_parse_setting_refuses_what_it_cannot_read(setting):
    with pytest.raises(ValueError):
        parse_setting(setting)


# ---------------------------------------------------------------- fit_gate.split_of

def test_split_of_is_fixed_by_the_answers_name():
    assert split_of(["shard0of4.pt", 7]) == split_of(("shard0of4.pt", 7))
    assert {split_of(["shard0of4.pt", number]) for number in range(200)} == {"train", "validation", "test"}


def test_split_of_is_about_sixty_twenty_twenty():
    parts = [split_of(["shard1of4.pt", number]) for number in range(2000)]
    assert 0.55 < parts.count("train") / 2000 < 0.65
    assert 0.16 < parts.count("validation") / 2000 < 0.24
    assert 0.16 < parts.count("test") / 2000 < 0.24
