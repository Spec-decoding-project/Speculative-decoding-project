"""Unit tests of the state predictor (dflash/stand_in.py).

Covers: _unit (scaling a vector to mean square 1), state_inputs (a block's states and the states
one token further), as_context against the drafter's own hidden_norm, project, the shape of the
predictor's output for each of its settings, that the mixing layers never let a token read a later
one, and saving and loading. The predictors here are tiny and random; nothing is trained and no
text is decoded.

Run:
    python -m pytest tests/test_stand_in.py -q
"""
import pytest
import torch

from dflash.stand_in import (
    Mixer, StatePredictor, _unit, as_context, load_predictor, project, save_predictor, state_inputs,
)
from tests.test_branches import make_models

SIZE = 16


def inputs(count, seed=0, memory=0):
    """Random inputs of the right shapes for a predictor reading `count` tokens."""
    torch.manual_seed(seed)
    vectors = lambda rows: torch.randn(rows, SIZE)
    recalled = vectors(memory) if memory else None
    return vectors(count), vectors(count), vectors(count), vectors(1), torch.arange(count), vectors(count), recalled


def tiny(**options):
    torch.manual_seed(1)
    return StatePredictor(SIZE, inner=8, hidden=16, block=8, heads=2, **options).eval()


# ---------------------------------------------------------------- _unit, state_inputs

def test_unit_scales_to_mean_square_one_and_keeps_the_direction():
    values = torch.tensor([[3.0, 4.0], [0.5, 0.0]])
    out = _unit(values)
    assert torch.allclose(out.pow(2).mean(dim=-1), torch.ones(2))
    assert torch.allclose(out[0], values[0] / (12.5 ** 0.5))


def test_unit_of_zeros_is_zeros():
    assert torch.equal(_unit(torch.zeros(2, 4)), torch.zeros(2, 4))


def test_state_inputs_gives_each_state_and_the_one_after_it():
    block = torch.arange(12.0).view(4, 3)
    states, following = state_inputs(block, 2)
    assert torch.equal(states, block[:2]) and torch.equal(following, block[1:3])


def test_state_inputs_gives_zeros_past_the_blocks_end():
    block = torch.arange(12.0).view(4, 3)
    states, following = state_inputs(block, 4)
    assert torch.equal(states, block)
    assert torch.equal(following[:3], block[1:]) and torch.equal(following[3], torch.zeros(3))


# ---------------------------------------------------------------- as_context, project

def test_as_context_is_the_drafters_own_norm():
    torch.manual_seed(2)
    _, draft = make_models(layers=1)
    with torch.no_grad():
        draft.hidden_norm.weight.normal_(mean=1.0, std=0.2)
    written = torch.randn(3, SIZE, dtype=torch.float64)
    assert torch.allclose(as_context(draft, written), draft.hidden_norm(written), atol=1e-10)


def test_project_is_the_drafters_map_then_its_norm():
    torch.manual_seed(3)
    _, draft = make_models(layers=1)
    features = torch.randn(1, 4, draft.fc.in_features)                    # 32-bit: project converts
    out = project(draft, features)
    assert out.shape == (1, 4, SIZE) and out.dtype == draft.fc.weight.dtype
    assert torch.allclose(out, draft.hidden_norm(draft.fc(features.double())))


# ---------------------------------------------------------------- StatePredictor

@pytest.mark.parametrize("options", [
    {},
    {"coming": True},
    {"layers": 1},
    {"coming": True, "layers": 2, "memory": 3},
])
def test_the_predictor_writes_one_vector_per_token(options):
    predictor = tiny(**options)
    out = predictor(*inputs(5, memory=options.get("memory", 0)))
    assert out.shape == (5, SIZE) and torch.isfinite(out).all()
    assert predictor.sizes["size"] == SIZE and predictor.sizes["coming"] == options.get("coming", False)


def test_parts_are_built_only_when_their_setting_asks_for_them():
    assert tiny().from_coming is None and len(tiny().mix) == 0
    assert tiny(coming=True).from_coming is not None
    assert tiny(layers=1).remember is None                       # memory needs both layers and memory
    assert tiny(layers=1, memory=2).remember is not None


def test_without_mixing_each_vector_depends_on_its_own_token_only():
    predictor = tiny(coming=True)
    states, following, tokens, last, places, coming, _ = inputs(5)
    whole = predictor(states, following, tokens, last, places, coming)
    part = predictor(states[2:3], following[2:3], tokens[2:3], last, places[2:3], coming[2:3])
    assert torch.allclose(whole[2:3], part, atol=1e-6)


def test_with_mixing_a_vector_does_not_depend_on_later_tokens():
    predictor = tiny(coming=True, layers=2, memory=3)
    states, following, tokens, last, places, coming, recalled = inputs(6, memory=3)
    whole = predictor(states, following, tokens, last, places, coming, recalled)
    start = predictor(states[:3], following[:3], tokens[:3], last, places[:3], coming[:3], recalled)
    assert torch.allclose(whole[:3], start, atol=1e-5)
    changed = tokens.clone()
    changed[4] += 1.0                                             # an earlier token does change later ones
    assert not torch.allclose(predictor(states, following, changed, last, places, coming, recalled)[5], whole[5], atol=1e-5)


def test_the_place_in_the_block_changes_the_vector():
    predictor = tiny()
    states, following, tokens, last, _, _, _ = inputs(1)
    first = predictor(states, following, tokens, last, torch.tensor([0]))
    later = predictor(states, following, tokens, last, torch.tensor([5]))
    assert not torch.allclose(first, later)


# ---------------------------------------------------------------- Mixer

def test_a_mixer_keeps_the_shape_and_looks_only_backwards():
    torch.manual_seed(4)
    mixer = Mixer(16, 2, remember=True).eval()
    values, memory = torch.randn(1, 5, 16), torch.randn(1, 3, 16)
    out = mixer(values, memory)
    assert out.shape == values.shape
    changed = values.clone()
    changed[0, 3] += 1.0
    again = mixer(changed, memory)
    assert torch.allclose(again[0, :3], out[0, :3], atol=1e-5)
    assert not torch.allclose(again[0, 3:], out[0, 3:], atol=1e-5)


def test_a_mixer_without_memory_ignores_what_it_is_given():
    torch.manual_seed(5)
    mixer = Mixer(16, 2, remember=False).eval()
    values = torch.randn(1, 4, 16)
    assert mixer.recall is None
    assert torch.equal(mixer(values, None), mixer(values, torch.randn(1, 2, 16)))


# ---------------------------------------------------------------- save, load

def test_save_and_load_give_back_the_same_predictor(tmp_path):
    predictor = tiny(coming=True, layers=1, memory=2)
    path = str(tmp_path / "predictor.pt")
    save_predictor(path, predictor, {"answers": 4})
    loaded, notes = load_predictor(path, "cpu")
    assert notes == {"answers": 4} and loaded.sizes == predictor.sizes and not loaded.training
    given = inputs(4, memory=2)
    assert torch.allclose(loaded(*given), predictor(*given), atol=2e-2)      # saved as 16-bit numbers


def test_save_without_notes_loads_empty_notes(tmp_path):
    path = str(tmp_path / "predictor.pt")
    save_predictor(path, tiny())
    assert load_predictor(path, "cpu")[1] == {}
