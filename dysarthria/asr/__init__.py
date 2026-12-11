from dataclasses import dataclass


@dataclass
class Hypothesis:
    text: str           # normalised text
    source: str         # "whisper" | "wav2vec2"
    score: float        # model log-probability (length-normalised for Whisper, total for CTC)
    rank: int = 0

    def to_dict(self) -> dict:
        return {"text": self.text, "source": self.source, "score": self.score, "rank": self.rank}

    @classmethod
    def from_dict(cls, d: dict) -> "Hypothesis":
        return cls(d["text"], d["source"], float(d["score"]), int(d.get("rank", 0)))
