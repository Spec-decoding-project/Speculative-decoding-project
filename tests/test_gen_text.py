"""Unit tests of the helpers of the script that writes the training answers (nexus/gen_text.py).

Covers: without_known (dropping prompts already answered and repeated prompts), batches_by_memory
(grouping prompts so that a batch fits the GPU's memory), and cut_at_stop (ending an answer at its
first stop token). All on small hand-made lists; no model is run.

Run:
    python -m pytest tests/test_gen_text.py -q
"""
from nexus.gen_text import batches_by_memory, cut_at_stop, without_known


def test_without_known_drops_known_and_repeated_prompts_and_keeps_the_order():
    encoded = [("a", [1, 2]), ("b", [3]), ("c", [1, 2]), ("d", [4, 5]), ("e", [3])]
    assert without_known(encoded, known=[[4, 5]]) == [("a", [1, 2]), ("b", [3])]
    assert without_known(encoded, known=[]) == [("a", [1, 2]), ("b", [3]), ("d", [4, 5])]
    assert without_known([], known=[[1]]) == []


def test_batches_put_prompts_of_similar_length_together():
    encoded = [("long", [0] * 30), ("short", [0] * 2), ("mid", [0] * 10), ("short2", [0] * 3)]
    batches = batches_by_memory(encoded, max_new_tokens=10, row_tokens=40)
    # two short rows fit: 2 x (3 + 10) <= 40; a third row of length 10 would not: 3 x (10 + 10) > 40
    assert [[name for name, _ in batch] for batch in batches] == [["short", "short2"], ["mid"], ["long"]]


def test_no_batch_is_larger_than_the_memory_allows():
    encoded = [(str(length), [0] * length) for length in (1, 2, 3, 5, 8, 13, 21, 34)]
    batches = batches_by_memory(encoded, max_new_tokens=4, row_tokens=50)
    assert sorted(name for batch in batches for name, _ in batch) == sorted(name for name, _ in encoded)
    for batch in batches:
        longest = max(len(tokens) for _, tokens in batch)
        assert len(batch) == 1 or len(batch) * (longest + 4) <= 50


def test_a_batch_has_at_most_the_largest_number_of_rows():
    encoded = [(str(number), [0]) for number in range(10)]
    batches = batches_by_memory(encoded, max_new_tokens=1, row_tokens=10 ** 6, largest=4)
    assert [len(batch) for batch in batches] == [4, 4, 2]


def test_a_prompt_too_long_for_the_memory_still_gets_its_own_batch():
    assert batches_by_memory([("huge", [0] * 100)], max_new_tokens=10, row_tokens=20) == [[("huge", [0] * 100)]]


def test_cut_at_stop_ends_at_the_first_stop_token():
    assert cut_at_stop([5, 6, 9, 7, 9], stops={9}) == ([5, 6, 9], True)
    assert cut_at_stop([5, 6, 7], stops={9}) == ([5, 6, 7], False)
    assert cut_at_stop([], stops={9}) == ([], False)
    assert cut_at_stop([8, 5], stops={8, 9}) == ([8], True)
