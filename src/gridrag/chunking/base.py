from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Chunk:
    section: str                  # A, C:NR, TS 6:00-7:45, sheet:IR-Line:2, window 3, ...
    body: str
    header: str = ""              # contextual header; empty for the baselines
    geo_codes: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        """What gets embedded, BM25-indexed and shown to the LLM."""
        return f"{self.header}\n{self.body}" if self.header else self.body

    @property
    def n_words(self) -> int:
        return len(self.text.split())


@dataclass(frozen=True)
class ChunkParams:
    fixed_words: int = 200
    fixed_overlap: int = 40
    max_table_rows: int = 30
    ts_block_slots: int = 4

    @classmethod
    def from_settings(cls, settings) -> "ChunkParams":
        get = lambda k, d: int(settings.get("chunking", k, d))  # noqa: E731
        return cls(get("fixed_words", 200), get("fixed_overlap", 40), get("max_table_rows", 30), get("ts_block_slots", 4))


def batched(items: list, n: int) -> list[list]:
    n = max(1, n)
    return [items[i:i + n] for i in range(0, len(items), n)] or [[]]
