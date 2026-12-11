"""Word and character error rate, computed corpus-level (total edits / total reference words)."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from .text import normalize


@dataclass
class ErrorCounts:
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    ref_len: int = 0

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def rate(self) -> float:
        return self.errors / self.ref_len if self.ref_len else 0.0

    def __iadd__(self, other: "ErrorCounts") -> "ErrorCounts":
        self.substitutions += other.substitutions
        self.deletions += other.deletions
        self.insertions += other.insertions
        self.ref_len += other.ref_len
        return self


def align_counts(ref: list, hyp: list) -> ErrorCounts:
    """Levenshtein alignment returning S/D/I counts."""
    n, m = len(ref), len(hyp)
    # each cell: (cost, S, D, I)
    prev = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        cur = [(i, 0, i, 0)]
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                best = prev[j - 1]
            else:
                c_s, c_d, c_i = prev[j - 1], prev[j], cur[j - 1]
                best = min(
                    (c_s[0] + 1, c_s[1] + 1, c_s[2], c_s[3]),
                    (c_d[0] + 1, c_d[1], c_d[2] + 1, c_d[3]),
                    (c_i[0] + 1, c_i[1], c_i[2], c_i[3] + 1),
                )
            cur.append(best)
        prev = cur
    _, s, d, ins = prev[m]
    return ErrorCounts(s, d, ins, n)


def word_counts(ref: str, hyp: str) -> ErrorCounts:
    return align_counts(normalize(ref).split(), normalize(hyp).split())


def char_counts(ref: str, hyp: str) -> ErrorCounts:
    return align_counts(list(normalize(ref)), list(normalize(hyp)))


def wer(refs: list[str] | str, hyps: list[str] | str) -> float:
    if isinstance(refs, str):
        refs, hyps = [refs], [hyps]
    total = ErrorCounts()
    for r, h in zip(refs, hyps, strict=True):
        total += word_counts(r, h)
    return total.rate


def cer(refs: list[str] | str, hyps: list[str] | str) -> float:
    if isinstance(refs, str):
        refs, hyps = [refs], [hyps]
    total = ErrorCounts()
    for r, h in zip(refs, hyps, strict=True):
        total += char_counts(r, h)
    return total.rate


def grouped_wer(records: list[dict], hyp_key: str, group_key: str) -> dict[str, dict]:
    """WER per group (speaker, severity, ...). Records need 'text' and hyp_key."""
    groups: dict[str, ErrorCounts] = defaultdict(ErrorCounts)
    sizes: dict[str, int] = defaultdict(int)
    for rec in records:
        g = str(rec[group_key])
        groups[g] += word_counts(rec["text"], rec[hyp_key])
        sizes[g] += 1
    return {g: {"wer": c.rate, "utterances": sizes[g], "ref_words": c.ref_len,
                "sub": c.substitutions, "del": c.deletions, "ins": c.insertions}
            for g, c in sorted(groups.items())}
