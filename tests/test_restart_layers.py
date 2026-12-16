"""Unit tests of DLayer (dflash/restart_layers.py), one function or method at a time.

Covers: CandidateScores (the corrector's mix of the two runs' scores), candidate_scores,
the checks in RestartLayers' constructor, which parameters are trained, how a token is written
into the first run's states (enter, enter_block, enter_blocks, with_states), merge, and saving
and loading. Nothing here decodes text; the tests that run DLayer inside the decoding loop are in
tests/test_restart.py.

The drafter is a very small one with random weights in 64-bit numbers (make_models), so the
comparisons are exact and the file runs in a few seconds on a CPU.

Run:
    python -m pytest tests/test_restart_layers.py -q
"""
import math

import pytest
import torch
from torch import nn

from dflash.adapt import ADAPTED, LowRank
from dflash.model import _output_head
from dflash.restart_layers import (
    CandidateScores, RestartLayers, candidate_scores, load_restart_layers, save_restart_layers,
)
from tests.test_branches import make_models

SIZE = 16     # hidden size of the small models


def small(layers=3, **options):
    """A small target and drafter, and DLayer built on the drafter with `options`."""
    target, draft = make_models(layers=layers)
    return target, draft, RestartLayers(draft, **{"count": 1, "rank": 4, **options})


# ---------------------------------------------------------------- CandidateScores

def test_scores_start_as_the_first_runs_probabilities():
    """With equal scores from both runs and nothing trained, the candidates keep the first run's
    probabilities and "another token" gets what is left."""
    scores = CandidateScores(SIZE)
    first_log = torch.tensor([[0.5, 0.3]]).log()
    same = torch.tensor([[1.0, -2.0]])
    out = scores(first_log, same, same, torch.zeros(1, SIZE))
    assert out.shape == (1, 3)
    assert torch.allclose(out.exp(), torch.tensor([[0.5, 0.3, 0.2]]), atol=1e-6)


def test_a_higher_second_score_raises_that_candidate():
    """The second run's score enters as its difference from the first run's score."""
    scores = CandidateScores(SIZE)
    first_log = torch.tensor([[0.4, 0.4]]).log()
    first = torch.zeros(1, 2)
    second = torch.tensor([[1.0, 0.0]])
    out = scores(first_log, first, second, torch.zeros(1, SIZE)).exp().detach()
    assert out[0, 0] > 0.4 > out[0, 1]
    assert math.isclose(float(out.sum()), 1.0, abs_tol=1e-6)
    # the two candidates' odds change by exactly e^(strength * difference) = e
    assert math.isclose(float(out[0, 0] / out[0, 1]), math.e, rel_tol=1e-5)


def test_strength_scales_the_second_runs_change():
    scores = CandidateScores(SIZE)
    with torch.no_grad():
        scores.strength.fill_(0.0)
    first_log = torch.tensor([[0.5, 0.3]]).log()
    out = scores(first_log, torch.zeros(1, 2), torch.tensor([[5.0, -5.0]]), torch.zeros(1, SIZE))
    assert torch.allclose(out.exp(), torch.tensor([[0.5, 0.3, 0.2]]), atol=1e-6)


def test_the_counts_lift_is_weighted_by_whether_the_branch_left_the_first_path():
    scores = CandidateScores(SIZE, on_path=0.25, off_path=0.75)
    first_log = torch.tensor([[0.4, 0.4], [0.4, 0.4]]).log()
    zero = torch.zeros(2, 2)
    lift = torch.tensor([[2.0, 0.0], [2.0, 0.0]])
    off = torch.tensor([False, True])
    out = scores(first_log, zero, zero, torch.zeros(2, SIZE), lift=lift, off=off)
    odds = (out[:, 0] - out[:, 1]).detach().tolist()          # log-odds of the lifted candidate over the other
    assert math.isclose(odds[0], 0.25 * 2.0, rel_tol=1e-5)
    assert math.isclose(odds[1], 0.75 * 2.0, rel_tol=1e-5)


def test_scores_are_normalized_for_any_input():
    torch.manual_seed(0)
    scores = CandidateScores(SIZE)
    first_log = torch.randn(5, 7).log_softmax(dim=-1) - 0.3        # the candidates hold less than all probability
    out = scores(first_log, torch.randn(5, 7), torch.randn(5, 7), torch.randn(5, SIZE))
    assert out.shape == (5, 8)
    assert torch.allclose(out.exp().sum(dim=-1), torch.ones(5), atol=1e-5)


# ---------------------------------------------------------------- candidate_scores

def test_candidate_scores_match_the_whole_output_head():
    """Scoring only the candidates gives what the full head gives at those tokens."""
    torch.manual_seed(1)
    target, draft = make_models(layers=2)
    head = _output_head(target)
    states = torch.randn(3, 5, SIZE, dtype=torch.float64)
    candidates = torch.randint(0, 32, (3, 5, 4))
    whole = draft.compute_logits(states, head)
    assert torch.allclose(candidate_scores(draft, head, states, candidates), whole.gather(-1, candidates))


def test_candidate_scores_refuse_a_drafter_that_caps_its_scores():
    target, draft = make_models(layers=2)
    draft.config.final_logit_softcapping = 30.0
    with pytest.raises(ValueError):
        candidate_scores(draft, _output_head(target), torch.zeros(1, SIZE, dtype=torch.float64), torch.zeros(1, 2, dtype=torch.long))


# ---------------------------------------------------------------- RestartLayers: construction

@pytest.mark.parametrize("options", [
    {"count": 0},                                  # no layer at all
    {"count": 4},                                  # more layers than the drafter has
    {"count": 3},                                  # all layers, but without reading the tokens
    {"count": 1, "states_in_block": True},         # states in the block need reveal
])
def test_constructor_refuses_impossible_settings(options):
    _, draft = make_models(layers=3)
    with pytest.raises(ValueError):
        RestartLayers(draft, rank=4, **options)


def test_the_copy_is_the_drafters_last_layer_and_the_drafter_is_untouched():
    _, draft, second = small()
    before = {name: value.clone() for name, value in draft.state_dict().items()}
    assert second.first == 2 and len(second.layers) == 1
    assert second.layers[0] is not draft.layers[-1]
    copied = second.layers[0].self_attn.k_proj.weight          # k_proj is not adapted: a plain copy
    assert torch.equal(copied, draft.layers[-1].self_attn.k_proj.weight)
    with torch.no_grad():
        for adapter in second.adapters:
            adapter.up.normal_()
    assert all(torch.equal(value, before[name]) for name, value in draft.state_dict().items())


def test_only_the_low_rank_updates_and_token_maps_are_trained():
    _, _, second = small()
    trained = {id(parameter) for parameter in second.trained()}
    expected = {id(second.token_down.weight), id(second.token_up.weight)}
    for adapter in second.adapters:
        expected |= {id(adapter.down), id(adapter.up)}
        assert not adapter.base.weight.requires_grad
    assert trained == expected
    assert len(second.adapters) == len(ADAPTED)                 # one per adapted projection of the one layer


def test_the_corrector_also_trains_its_candidate_scores():
    _, _, second = small(reveal=True, scores=True)
    assert isinstance(second.scores, CandidateScores) and second.sizes["scores"] is True
    trained = {id(parameter) for parameter in second.trained()}
    assert {id(parameter) for parameter in second.scores.parameters()} <= trained


def test_sizes_record_the_settings():
    _, _, second = small(reveal=True)
    assert second.sizes == {"count": 1, "rank": 4, "reveal": True, "states_in_block": False}


# ---------------------------------------------------------------- writing tokens into the states

def test_enter_replaces_the_mask_by_the_token_at_the_first_place_only():
    torch.manual_seed(2)
    _, _, second = small()
    states = torch.randn(5, SIZE, dtype=torch.float64)
    token_in, mask_in = torch.randn(SIZE, dtype=torch.float64), torch.randn(SIZE, dtype=torch.float64)
    out = second.enter(states, token_in, mask_in)
    assert out.shape == states.shape
    assert torch.allclose(out[0], states[0] + token_in - mask_in)       # the trained map starts at nothing
    assert torch.equal(out[1:], states[1:])


def test_enter_adds_the_trained_map_of_the_token():
    torch.manual_seed(3)
    _, _, second = small()
    with torch.no_grad():
        second.token_up.weight.normal_()
    states = torch.zeros(2, SIZE, dtype=torch.float64)
    token_in = torch.randn(SIZE, dtype=torch.float64)
    out = second.enter(states, token_in, torch.zeros(SIZE, dtype=torch.float64))
    unit = token_in * token_in.pow(2).mean().rsqrt()
    added = second.token_up(second.token_down(unit.to(second.token_down.weight.dtype)))
    assert torch.allclose(out[0], token_in + added.to(out.dtype))
    assert not torch.allclose(out[0], token_in)


def test_enter_block_writes_the_known_tokens_at_their_places():
    torch.manual_seed(4)
    _, _, second = small(reveal=True)
    states = torch.randn(6, SIZE, dtype=torch.float64)
    known_in = torch.randn(2, SIZE, dtype=torch.float64)
    mask_in = torch.randn(SIZE, dtype=torch.float64)
    out = second.enter_block(states, known_in, mask_in)
    assert torch.equal(out[0], states[0])                              # the block's first token is real already
    assert torch.allclose(out[1:3], states[1:3] + known_in - mask_in)
    assert torch.equal(out[3:], states[3:])
    assert second.enter_block(states, known_in[:0], mask_in) is states  # nothing known: nothing changes


def test_enter_blocks_is_enter_block_for_each_restart():
    torch.manual_seed(5)
    _, _, second = small(reveal=True)
    states = torch.randn(6, SIZE, dtype=torch.float64)
    tokens_in = torch.randn(2, 6, SIZE, dtype=torch.float64)
    mask_in = torch.randn(SIZE, dtype=torch.float64)
    known = torch.tensor([[False, True, False, False, False, False],
                          [False, True, True, True, False, False]])
    out = second.enter_blocks(states, tokens_in, mask_in, known)
    assert out.shape == (2, 6, SIZE)
    for row, count in enumerate((1, 3)):
        assert torch.allclose(out[row], second.enter_block(states, tokens_in[row, 1 : 1 + count], mask_in))


def test_with_states_adds_stand_ins_only_at_their_places():
    torch.manual_seed(6)
    _, _, second = small(reveal=True, states_in_block=True)
    entering = torch.randn(6, SIZE, dtype=torch.float64)
    stand_ins = torch.randn(2, SIZE, dtype=torch.float64)
    places = torch.tensor([1, 4])
    assert torch.equal(second.with_states(entering, stand_ins, places), entering)      # the map starts at nothing
    assert second.with_states(entering, stand_ins[:0], places[:0]) is entering
    with torch.no_grad():
        second.state_up.weight.normal_()
    out = second.with_states(entering, stand_ins, places)
    changed = (out != entering).any(dim=-1)
    assert changed.tolist() == [False, True, False, False, True, False]


# ---------------------------------------------------------------- merge, save, load

def test_merge_gives_the_same_outputs_through_plain_layers():
    torch.manual_seed(7)
    _, _, second = small()
    with torch.no_grad():
        for adapter in second.adapters:
            adapter.up.normal_(std=0.3)
    attention = second.layers[0].self_attn
    x = torch.randn(3, SIZE, dtype=torch.float64)
    assert isinstance(attention.q_proj, LowRank)
    before = attention.q_proj(x)
    assert second.merge() is second
    assert isinstance(attention.q_proj, nn.Linear) and second.adapters == []
    assert torch.allclose(attention.q_proj(x), before, atol=1e-5)


def test_save_and_load_give_back_the_trained_weights(tmp_path):
    torch.manual_seed(8)
    _, draft, second = small(reveal=True, scores=True)
    with torch.no_grad():
        for adapter in second.adapters:
            adapter.up.normal_(std=0.3)
        second.token_up.weight.normal_(std=0.3)
        second.scores.strength.fill_(0.7)
    path = str(tmp_path / "warm-test.pt")
    save_restart_layers(path, second, {"answers": 3})
    loaded, notes = load_restart_layers(path, draft)
    assert notes == {"answers": 3} and loaded.sizes == second.sizes
    assert math.isclose(float(loaded.scores.strength.detach()), 0.7, rel_tol=1e-6)
    for new, old in zip(loaded.adapters, second.adapters):               # saved as 16-bit numbers
        assert torch.allclose(new.up, old.up, atol=2e-3) and torch.allclose(new.down, old.down, atol=2e-3)
    assert torch.allclose(loaded.token_up.weight, second.token_up.weight, atol=2e-3)


def test_load_can_add_an_option_the_saved_layers_did_not_have(tmp_path):
    _, draft, second = small(reveal=True)
    path = str(tmp_path / "warm-plain.pt")
    save_restart_layers(path, second)
    loaded, notes = load_restart_layers(path, draft, states_in_block=True)
    assert notes == {} and loaded.states_in_block and loaded.state_up is not None
    assert not loaded.state_up.weight.any()                              # the new map starts at nothing
