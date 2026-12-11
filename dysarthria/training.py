"""Shared pieces for fine-tuning: a manifest-backed dataset and argument helpers."""
from __future__ import annotations

import argparse
import os
import random

from .audio import load_audio, speed_perturb
from .data.manifest import Utterance, read_manifest

MAX_SECONDS = 30.0


class ManifestDataset:
    """Loads audio lazily; optional speed perturbation (0.9x / 1.0x / 1.1x) for training.

    Speed perturbation is a cheap, well-established augmentation for dysarthric
    ASR, where training data per speaker is small.
    """

    def __init__(self, rows: list[Utterance], transform, augment: bool = False):
        self.rows = rows
        self.transform = transform
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        audio = load_audio(row.path)
        if self.augment:
            audio = speed_perturb(audio, random.choice([0.9, 1.0, 1.0, 1.1]))
        audio = audio[: int(MAX_SECONDS * 16_000)]
        return self.transform(audio, row.text)


def load_splits(manifest: str, datasets: list[str] | None, max_train: int | None, max_eval: int | None):
    train = read_manifest(manifest, "train", datasets)
    val = read_manifest(manifest, "val", datasets)
    if not train:
        raise SystemExit(f"No training rows in {manifest} for datasets={datasets}")
    rng = random.Random(0)
    rng.shuffle(train)
    rng.shuffle(val)
    if max_train:
        train = train[:max_train]
    if max_eval:
        val = val[:max_eval]
    return train, val


def common_args(description: str, default_model: str, default_out: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--datasets", default="torgo,uaspeech", help="Comma-separated subset to train on")
    ap.add_argument("--model", default=default_model)
    ap.add_argument("--output", default=default_out)
    ap.add_argument("--epochs", type=float, default=5)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--eval-steps", type=int, default=1000)
    ap.add_argument("--max-train-samples", type=int)
    ap.add_argument("--max-eval-samples", type=int, default=500,
                    help="Cap validation size so periodic evaluation stays fast")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--no-fp16", action="store_true")
    # Windows starts workers by pickling the dataset, and its transform is a closure that
    # cannot be pickled, so load data in the main process there.
    ap.add_argument("--workers", type=int, default=0 if os.name == "nt" else 2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-total-limit", type=int, default=2,
                    help="Checkpoints kept on disk (each Whisper-small one is about 3 GB)")
    ap.add_argument("--resume", action="store_true",
                    help="Continue from the last checkpoint in --output if there is one")
    return ap


def resume_from(output: str, resume: bool):
    """Value for Trainer.train(resume_from_checkpoint=...)."""
    from pathlib import Path

    if resume and any(Path(output).glob("checkpoint-*")):
        print(f"Resuming from the last checkpoint in {output}")
        return True
    return None
