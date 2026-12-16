"""Unit tests of the output head over a short list of tokens (dflash/shortlist.py).

Covers: Shortlist.best and best_few against the whole output head (the best listed token, tokens
added for one call, tokens given twice), the refusal of a head with a bias, and the token counts
the list is made from (count_tokens, save_counts, common_tokens). The head is a small random
linear layer; no model is run.

Run:
    python -m pytest tests/test_shortlist.py -q
"""
import pytest
import torch
from torch import nn

from dflash.shortlist import Shortlist, common_tokens, count_tokens, save_counts

VOCABULARY, SIZE = 12, 6


def head(seed=0):
    torch.manual_seed(seed)
    return nn.Linear(SIZE, VOCABULARY, bias=False)


def test_a_head_with_bias_is_refused():
    with pytest.raises(ValueError):
        Shortlist(nn.Linear(SIZE, VOCABULARY, bias=True), torch.tensor([0, 1]))


def test_best_is_the_whole_heads_best_token_among_the_listed_ones():
    layer = head()
    listed = torch.tensor([1, 4, 7, 9])
    states = torch.randn(5, 3, SIZE)
    whole = layer(states)
    expected = listed[whole[..., listed].argmax(dim=-1)]
    assert torch.equal(Shortlist(layer, listed).best(states), expected)


def test_a_list_of_every_token_gives_the_whole_heads_answer():
    layer = head(1)
    states = torch.randn(8, SIZE)
    assert torch.equal(Shortlist(layer, torch.arange(VOCABULARY)).best(states), layer(states).argmax(dim=-1))


def test_tokens_added_for_a_call_can_be_chosen():
    layer = head(2)
    states = torch.randn(20, SIZE)
    right = layer(states).argmax(dim=-1)
    short = Shortlist(layer, torch.tensor([0]))
    assert not torch.equal(short.best(states), right)
    assert torch.equal(short.best(states, also=right), right)                  # every right token is now offered
    assert torch.equal(short.best(states, also=torch.tensor([0])), short.best(states))    # already listed: no change


def test_best_few_gives_the_best_tokens_in_order_with_log_probabilities_among_the_offered():
    layer = head(3)
    listed = torch.tensor([2, 3, 5, 8, 11])
    states = torch.randn(4, SIZE)
    tokens, logs = Shortlist(layer, listed).best_few(states, few=3)
    among = layer(states)[:, listed].log_softmax(dim=-1)
    best = among.topk(3, dim=-1)
    assert torch.equal(tokens, listed[best.indices]) and torch.allclose(logs, best.values, atol=1e-6)
    assert (logs[:, :-1] >= logs[:, 1:]).all()


def test_best_few_offers_a_token_given_twice_only_once():
    layer = head(4)
    states = torch.randn(3, SIZE)
    tokens, _ = Shortlist(layer, torch.tensor([0, 1])).best_few(states, few=10, also=torch.tensor([6, 6, 1, 6]))
    assert tokens.shape == (3, 3)                                              # 0, 1 and 6: fewer than asked for
    assert all(sorted(row) == [0, 1, 6] for row in tokens.tolist())


def test_best_few_scale_changes_the_probabilities_but_not_the_order():
    layer = head(5)
    short = Shortlist(layer, torch.arange(VOCABULARY))
    states = torch.randn(2, SIZE)
    plain_tokens, plain_logs = short.best_few(states, few=4)
    sharp_tokens, sharp_logs = short.best_few(states, few=4, scale=3.0)
    assert torch.equal(plain_tokens, sharp_tokens)
    assert (sharp_logs[:, 0] > plain_logs[:, 0]).all()                         # sharper: more on the best token


def test_count_tokens_counts_over_all_sequences():
    counts = count_tokens([torch.tensor([1, 1, 3]), torch.tensor([[3, 0], [3, 1]])], vocabulary=5)
    assert counts.tolist() == [1, 3, 0, 3, 0]


def test_saved_counts_give_the_most_common_tokens(tmp_path):
    path = str(tmp_path / "counts.pt")
    save_counts(path, torch.tensor([5, 0, 9, 2, 7]), {"answers": 2})
    assert common_tokens(path, 3).tolist() == [2, 4, 0]
    assert sorted(common_tokens(path, 50).tolist()) == [0, 1, 2, 3, 4]         # more than there are: all of them
    assert torch.load(path)["notes"] == {"answers": 2}
    assert not (tmp_path / "counts.pt.tmp").exists()
