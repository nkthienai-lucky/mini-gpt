"""Torch-free character vocabulary shared by training and serving."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TypeVar

_V = TypeVar("_V", bound="CharVocab")


class CharVocab:
    """A deterministic character-to-integer vocabulary with no torch dependency."""

    def __init__(self, stoi: dict[str, int]) -> None:
        self.stoi = dict(stoi)
        self.itos = {index: char for char, index in self.stoi.items()}

    @classmethod
    def from_text(cls: type[_V], text: str) -> _V:
        if len(text) < 2:
            raise ValueError("text must contain at least two characters")
        return cls({char: index for index, char in enumerate(sorted(set(text)))})

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    def encode_ids(self, text: str) -> list[int]:
        unknown = sorted(set(text) - self.stoi.keys())
        if unknown:
            raise ValueError(f"text contains unknown characters: {unknown!r}")
        return [self.stoi[char] for char in text]

    def decode(self, ids: Iterable[int]) -> str:
        try:
            return "".join(self.itos[int(index)] for index in ids)
        except KeyError as exc:
            raise ValueError(f"unknown token id: {exc.args[0]}") from exc
