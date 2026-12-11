"""Scan TORGO and UA-Speech and write a speaker-independent manifest.

    python scripts/prepare_data.py --torgo D:/data/TORGO --uaspeech D:/data/UASpeech \
        --out data/manifest.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dysarthria.data import DEFAULT_SPLITS, assign_splits, write_manifest  # noqa: E402
from dysarthria.data.splits import parse_speaker_list  # noqa: E402
from dysarthria.data.torgo import scan_torgo  # noqa: E402
from dysarthria.data.uaspeech import scan_uaspeech, uaspeech_vocabulary  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--torgo", help="TORGO root folder")
    ap.add_argument("--uaspeech", help="UA-Speech root folder (contains audio/ and doc/)")
    ap.add_argument("--uaspeech-wordlist", help="Override path to speaker_wordlist.xls or a CSV export")
    ap.add_argument("--uaspeech-mics", default="M5", help="Comma-separated UA-Speech channels to use")
    ap.add_argument("--uaspeech-noisereduce", action="store_true", help="Use audio/noisereduce if present")
    ap.add_argument("--torgo-mics", default="headMic,arrayMic")
    ap.add_argument("--torgo-test", help="Comma-separated TORGO test speakers")
    ap.add_argument("--torgo-val")
    ap.add_argument("--uaspeech-test")
    ap.add_argument("--uaspeech-val")
    ap.add_argument("--out", default="data/manifest.csv")
    args = ap.parse_args()

    if not args.torgo and not args.uaspeech:
        ap.error("give --torgo and/or --uaspeech")

    splits = json.loads(json.dumps(DEFAULT_SPLITS))
    for ds in ("torgo", "uaspeech"):
        for part in ("test", "val"):
            value = getattr(args, f"{ds}_{part}")
            if value is not None:
                splits[ds][part] = parse_speaker_list(value)

    rows = []
    if args.torgo:
        rows += scan_torgo(args.torgo, tuple(m.strip() for m in args.torgo_mics.split(",")))
    if args.uaspeech:
        rows += scan_uaspeech(args.uaspeech, args.uaspeech_wordlist,
                              tuple(m.strip() for m in args.uaspeech_mics.split(",")),
                              args.uaspeech_noisereduce)
    if not rows:
        sys.exit("No utterances found; check the dataset paths.")

    rows = assign_splits(rows, splits)
    out = Path(args.out)
    write_manifest(rows, out)

    vocab = uaspeech_vocabulary(rows)
    if vocab:
        (out.parent / "uaspeech_vocab.txt").write_text("\n".join(vocab), encoding="utf-8")

    counts = Counter((r.dataset, r.split) for r in rows)
    print(f"Wrote {len(rows)} utterances to {out}")
    for (ds, split), n in sorted(counts.items()):
        spk = sorted({r.speaker for r in rows if r.dataset == ds and r.split == split})
        print(f"  {ds:9s} {split:5s} {n:6d} utts  speakers: {', '.join(spk)}")
    unseen = sum(1 for r in rows if r.split == "test" and not r.prompt_seen_in_train)
    print(f"  test utterances whose text never appears in training: {unseen}")


if __name__ == "__main__":
    main()
