from __future__ import annotations

from collections.abc import Iterable

MATCH = 6
FIRST_DRAFT = 4


class TextDraft:
    def __init__(self, tokens: Iterable[int], limit: int) -> None:
        if limit < 1:
            raise ValueError("limit must be positive")
        self.limit = limit
        self.size = min(FIRST_DRAFT, limit)
        self.drafted = 0
        self.accepted = 0
        self._tokens: list[int] = []
        self._following: dict[tuple[int, ...], int] = {}
        self.extend(tokens)

    def extend(self, tokens: Iterable[int]) -> None:
        for token in tokens:
            if len(self._tokens) >= MATCH:
                self._following[tuple(self._tokens[-MATCH:])] = len(self._tokens)
            self._tokens.append(token)

    def propose(self, room: int) -> list[int]:
        start = self._following.get(tuple(self._tokens[-MATCH:]))
        if start is None or room < 1:
            return []
        return self._tokens[start : start + min(self.size, room)]

    def score(self, drafted: int, accepted: int) -> None:
        self.drafted += drafted
        self.accepted += accepted
        if accepted == drafted:
            self.size = min(self.limit, self.size * 2)
        else:
            self.size = min(self.limit, max(FIRST_DRAFT, accepted))
