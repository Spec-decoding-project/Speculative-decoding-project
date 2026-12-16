"""Unit tests of the output check (dflash/validation.py).

Covers: assert_same_tokens (equal outputs pass, the first differing position is named, a length
difference counts, and the warn mode records instead of raising) and check_greedy_output, which
decodes with the target alone and compares. The target here is a stub whose next token is always
the last token plus one, so the expected text is known without any model.

Run:
    python -m pytest tests/test_validation.py -q
"""
from types import SimpleNamespace

import pytest
import torch

from dflash import validation
from dflash.validation import assert_same_tokens, check_greedy_output

VOCABULARY = 10


class CountingTarget:
    """A stand-in for the target model: after token t it always says (t + 1) % VOCABULARY."""

    def __init__(self):
        self.calls = []

    def __call__(self, input_ids, past_key_values=None, **options):
        self.calls.append((input_ids.shape[1], past_key_values))
        logits = torch.zeros(1, 1, VOCABULARY)
        logits[0, 0, (int(input_ids[0, -1]) + 1) % VOCABULARY] = 1.0
        return SimpleNamespace(logits=logits, past_key_values=len(self.calls))


def test_equal_outputs_pass():
    tokens = torch.tensor([[1, 2, 3]])
    assert assert_same_tokens(tokens, tokens.clone(), "check") is None


@pytest.mark.parametrize("actual, expected, position", [
    ([[1, 2, 9, 4]], [[1, 2, 3, 4]], 2),      # a different token
    ([[1, 2, 3]], [[1, 2, 3, 4]], 3),         # one output is shorter
    ([[1, 2, 3, 4, 5]], [[1, 2, 3, 4]], 4),   # one output is longer
])
def test_a_mismatch_names_the_first_position_that_differs(actual, expected, position):
    with pytest.raises(RuntimeError, match=f"position {position};"):
        assert_same_tokens(torch.tensor(actual), torch.tensor(expected), "check")


def test_the_message_carries_the_label_and_both_lengths():
    with pytest.raises(RuntimeError, match=r"my label: .* lengths 2 vs 3"):
        assert_same_tokens(torch.tensor([[1, 2]]), torch.tensor([[1, 2, 3]]), "my label")


def test_warn_mode_records_the_mismatch_instead_of_raising(monkeypatch, capsys):
    monkeypatch.setenv("DFLASH_MISMATCH", "warn")
    monkeypatch.setattr(validation, "MISMATCHES", [])
    assert_same_tokens(torch.tensor([[1, 5]]), torch.tensor([[1, 2]]), "check")
    assert len(validation.MISMATCHES) == 1 and "position 1" in validation.MISMATCHES[0]
    assert "WARNING" in capsys.readouterr().err


def test_check_greedy_output_accepts_what_the_target_writes_alone():
    target = CountingTarget()
    prompt = torch.tensor([[3, 4]])
    check_greedy_output(target, prompt, torch.tensor([[3, 4, 5, 6, 7]]), max_new_tokens=3, stop_token_ids=[])
    # the prompt goes in once, then one token at a time with the cache of the call before
    assert [length for length, _ in target.calls] == [2, 1, 1]
    assert [cache for _, cache in target.calls] == [None, 1, 2]


def test_check_greedy_output_stops_at_a_stop_token():
    target = CountingTarget()
    check_greedy_output(target, torch.tensor([[3]]), torch.tensor([[3, 4, 5]]), max_new_tokens=50, stop_token_ids=[5])
    assert len(target.calls) == 2


def test_check_greedy_output_rejects_a_different_output():
    with pytest.raises(RuntimeError, match="Independent target check: .* position 3"):
        check_greedy_output(CountingTarget(), torch.tensor([[3, 4]]), torch.tensor([[3, 4, 5, 9, 7]]),
                            max_new_tokens=3, stop_token_ids=None)
