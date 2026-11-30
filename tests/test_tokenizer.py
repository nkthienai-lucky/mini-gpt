import pytest

from tokenizer import CharVocab


def test_from_text_builds_sorted_vocab():
    vocab = CharVocab.from_text("ba")

    assert vocab.stoi == {"a": 0, "b": 1}
    assert vocab.itos == {0: "a", 1: "b"}
    assert vocab.vocab_size == 2


def test_encode_ids_and_decode_round_trip():
    vocab = CharVocab.from_text("ba")

    assert vocab.encode_ids("ab") == [0, 1]
    assert vocab.decode([1, 0]) == "ba"
    assert vocab.decode(iter([0, 0, 1])) == "aab"


def test_encode_ids_rejects_unknown_characters():
    vocab = CharVocab.from_text("ba")

    with pytest.raises(ValueError, match="'z'"):
        vocab.encode_ids("az")


def test_decode_rejects_unknown_token_id():
    vocab = CharVocab.from_text("ba")

    with pytest.raises(ValueError, match="unknown token id"):
        vocab.decode([5])


def test_from_text_requires_two_characters():
    with pytest.raises(ValueError, match="at least two characters"):
        CharVocab.from_text("a")


def test_constructor_copies_mapping():
    stoi = {"a": 0, "b": 1}
    vocab = CharVocab(stoi)
    stoi["c"] = 2

    assert vocab.vocab_size == 2
