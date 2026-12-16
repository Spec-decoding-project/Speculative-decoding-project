"""Unit tests of the small pure functions of the decoding loop (dflash/redraft.py).

Covers: break_scores (where the first rejection is likely), lowest_break, the choice of break
positions (Branches.choose), confidence_features, and _tree_of_drafts, which joins a round's
drafts into one tree for the target to check. Each is tested on small hand-made inputs with the
expected values worked out by hand; no model is run. The tests that decode text with these parts
are in tests/test_redraft.py, tests/test_branches.py and tests/test_restart.py.

Run:
    python -m pytest tests/test_redraft_units.py -q
"""
import math
from types import SimpleNamespace

import pytest
import torch

from dflash.redraft import Branches, SelfRedraft, _tree_of_drafts, break_scores, confidence_features, lowest_break

CONFIDENCE = [0.9, 0.5, 0.8, 0.6]      # the drafter's probability of each of four draft tokens


def logits_with(confidence):
    """Draft logits [1, places, 3] whose most likely token at each place has the given probability."""
    rows = [[c, (1 - c) / 2, (1 - c) / 2] for c in confidence]
    return torch.tensor([rows]).log()


def round_with(confidence):
    """The part of a round's state that choosing breaks reads: the block and the draft's logits."""
    return SimpleNamespace(block_ids=torch.zeros(1, len(confidence) + 1, dtype=torch.long), draft_logits=logits_with(confidence))


# ---------------------------------------------------------------- break_scores

def test_break_scores_by_hand():
    """r(i) = c_1 ... c_i (1 - c_(i+1)): the first i tokens right, the next one wrong."""
    scores = break_scores(torch.tensor(CONFIDENCE))
    expected = [0.1, 0.9 * 0.5, 0.9 * 0.5 * 0.2, 0.9 * 0.5 * 0.8 * 0.4]
    assert scores.tolist() == pytest.approx(expected)


def test_break_scores_and_no_break_add_up_to_one():
    confidence = torch.tensor(CONFIDENCE)
    assert math.isclose(float(break_scores(confidence).sum() + confidence.prod()), 1.0, rel_tol=1e-6)


def test_break_scores_with_tokens_taken_as_right():
    """With the first token fixed as right, its confidence no longer counts."""
    scores = break_scores(torch.tensor(CONFIDENCE), fixed=1)
    assert scores.tolist() == pytest.approx([0.5, 0.5 * 0.2, 0.5 * 0.8 * 0.4])


def test_a_sure_draft_has_no_likely_break():
    assert break_scores(torch.ones(4)).tolist() == [0.0, 0.0, 0.0, 0.0]


# ---------------------------------------------------------------- lowest_break, Branches.choose

def test_lowest_break_is_one_only_for_the_same_drafter_with_nothing_switched():
    same, other = SelfRedraft(model=None, keep=1), SelfRedraft(model=object(), keep=1)
    assert lowest_break(same, None) == 1          # it would only repeat its first draft from position 0
    assert lowest_break(same, "switch") == 0
    assert lowest_break(other, None) == 0


def test_choose_returns_the_likeliest_breaks_most_likely_first():
    branches = Branches(k=3, differ="switch")
    # scores by position: 0.1, 0.45, 0.09, 0.144
    assert branches.choose(round_with(CONFIDENCE)) == [1, 3, 0]


def test_choose_skips_position_zero_when_the_same_drafter_would_repeat_itself():
    branches = Branches(k=3)
    assert branches.choose(round_with(CONFIDENCE)) == [1, 3, 2]


def test_choose_gives_fewer_breaks_when_the_block_is_short():
    assert Branches(k=4, differ="switch").choose(round_with([0.9, 0.5])) == [1, 0]


# ---------------------------------------------------------------- confidence_features

def test_confidence_features_are_the_confidences_then_the_break_scores():
    features = confidence_features(logits_with(CONFIDENCE))
    assert features.shape == (8,)
    assert features[:4].tolist() == pytest.approx(CONFIDENCE)
    assert features[4:].tolist() == pytest.approx(break_scores(torch.tensor(CONFIDENCE)).tolist())


# ---------------------------------------------------------------- _tree_of_drafts

def test_drafts_that_begin_alike_share_their_first_nodes():
    trunk = [7, 1, 2, 3]
    rows = [[7, 1, 5, 6],          # leaves the trunk after token 1
            [7, 4, -1, -1]]        # leaves it at once and ends early
    tokens, depths, parents, children, on_trunk = _tree_of_drafts(trunk, rows, deepest=3)
    assert tokens == [7, 1, 2, 3, 5, 6, 4]
    assert depths == [0, 1, 2, 3, 2, 3, 1]
    assert parents == [-1, 0, 1, 2, 1, 4, 0]
    assert on_trunk == 4                                # the trunk's nodes come first, in order
    assert children[0] == {1: 1, 4: 6} and children[1] == {2: 2, 5: 4}


def test_a_row_equal_to_the_trunk_adds_no_node():
    tokens, _, _, _, on_trunk = _tree_of_drafts([7, 1, 2], [[7, 1, 2]], deepest=2)
    assert tokens == [7, 1, 2] and on_trunk == 3


def test_no_node_lies_deeper_than_the_limit():
    tokens, depths, _, _, on_trunk = _tree_of_drafts([7, 1, 2, 3], [[7, 1, 5, 6]], deepest=2)
    assert tokens == [7, 1, 2, 5] and max(depths) == 2 and on_trunk == 3


def test_every_node_comes_after_its_parent():
    torch.manual_seed(0)
    trunk = [0] + torch.randint(1, 4, (6,)).tolist()
    rows = [[0] + torch.randint(1, 4, (6,)).tolist() for _ in range(8)]
    tokens, depths, parents, children, _ = _tree_of_drafts(trunk, rows, deepest=6)
    assert len(tokens) == len(depths) == len(parents) == len(children)
    for node in range(1, len(tokens)):
        assert parents[node] < node and depths[node] == depths[parents[node]] + 1
        assert children[parents[node]][tokens[node]] == node
