"""Speaker-independent WER evaluation of every pipeline stage.

    # 1) tune correction weights on validation speakers, 2) score unseen test speakers
    python scripts/evaluate.py --tune

    # compare against the un-fine-tuned models
    python scripts/evaluate.py --tag baseline --whisper openai/whisper-base \
        --wav2vec2 facebook/wav2vec2-base-960h

ASR n-best lists and LM scores are cached in results/hyps_<tag>_<split>.jsonl,
so re-running correction or tuning does not re-run the acoustic models.
Outputs: results/eval_<tag>.json (summary, shown in the Streamlit app) and
results/eval_<tag>_utterances.csv (per-utterance hypotheses).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dysarthria.asr import Hypothesis  # noqa: E402
from dysarthria.correction import (  # noqa: E402
    CorrectionWeights,
    LMCorrector,
    Vocabulary,
    max_plausible_words,
    score_candidates,
    tune_weights,
)
from dysarthria.data.manifest import read_manifest  # noqa: E402
from dysarthria.metrics import cer, grouped_wer, wer  # noqa: E402
from dysarthria.pipeline import ROOT, load_weights, resolve_model  # noqa: E402

SYSTEMS = {
    "whisper": "Whisper top-1",
    "wav2vec2": "Wav2Vec2 top-1",
    "fused_lm": "Whisper + Wav2Vec2 n-best fusion + LM",
    "generative": "+ generative LM correction",
}


def decode_split(rows, args, cache: Path) -> list[dict]:
    """Run both ASR models on every row (resumable), store n-best lists and LM scores."""
    done: dict[str, dict] = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            done[rec["utt_id"]] = rec
    todo = [r for r in rows if r.utt_id not in done]
    if todo:
        from dysarthria.asr.wav2vec2_asr import Wav2Vec2ASR
        from dysarthria.asr.whisper_asr import WhisperASR
        from dysarthria.audio import load_audio
        from dysarthria.correction import CausalLMScorer

        w_path, w_ok = resolve_model(args.whisper, args.whisper)
        v_path, v_ok = resolve_model(args.wav2vec2, args.wav2vec2)
        for path, ok in ((args.whisper, w_ok), (args.wav2vec2, v_ok)):
            if not ok and Path(path).parts[0] == "checkpoints":
                sys.exit(f"No fine-tuned model at {path}. Train it first, or pass a Hugging Face "
                         "model id (e.g. --whisper openai/whisper-base) to evaluate a baseline.")
        print(f"Decoding {len(todo)} utterances with\n  whisper:  {w_path}\n  wav2vec2: {v_path}")
        whisper = WhisperASR(w_path)
        w2v = Wav2Vec2ASR(v_path)
        lm = CausalLMScorer(args.lm) if args.lm else None
        corrector = LMCorrector(lm)
        vocab = Vocabulary(args.vocab_words) if args.vocab_words else None
        cache.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with cache.open("a", encoding="utf-8") as fh:
            for i in range(0, len(todo), args.batch_size):
                batch = todo[i:i + args.batch_size]
                audios = [load_audio(r.path) for r in batch]
                wh = whisper.transcribe_batch(audios, n_best=args.n_best)
                for r, a, wh_h in zip(batch, audios, wh):
                    wv_h = w2v.transcribe(a, n_best=args.n_best)
                    hyps = wh_h + wv_h
                    v = vocab if r.dataset == "uaspeech" else None
                    rec = {
                        "utt_id": r.utt_id, "text": r.text, "speaker": r.speaker, "dataset": r.dataset,
                        "severity": r.severity, "dysarthric": r.dysarthric,
                        "prompt_seen_in_train": r.prompt_seen_in_train, "split": r.split,
                        "duration": len(a) / 16_000,
                        "hyps": [h.to_dict() for h in hyps],
                        "lm_scores": corrector.lm_scores_for(hyps, v),
                    }
                    fh.write(json.dumps(rec) + "\n")
                    done[r.utt_id] = rec
                n = min(i + args.batch_size, len(todo))
                rate = n / max(time.time() - t0, 1e-6)
                print(f"  {n}/{len(todo)}  ({rate:.1f} utt/s)", end="\r", flush=True)
        print()
    return [done[r.utt_id] for r in rows if r.utt_id in done]


def apply_systems(records: list[dict], weights: CorrectionWeights, vocab, generative=None) -> None:
    for rec in records:
        hyps = [Hypothesis.from_dict(h) for h in rec["hyps"]]
        top = {src: next((h.text for h in hyps if h.source == src), "") for src in ("whisper", "wav2vec2")}
        rec["hyp_whisper"], rec["hyp_wav2vec2"] = top["whisper"], top["wav2vec2"]
        v = vocab if rec["dataset"] == "uaspeech" else None
        mw = max_plausible_words(rec["duration"]) if rec.get("duration") else None
        cands = score_candidates(hyps, weights, rec.get("lm_scores"), v, mw)
        rec["hyp_fused_lm"] = cands[0].text if cands else ""
        if generative is not None:
            fixed = generative([c.text for c in cands]) if cands and not v else None
            rec["hyp_generative"] = fixed or rec["hyp_fused_lm"]


def summarise(records: list[dict], systems: list[str]) -> dict:
    out = {"utterances": len(records), "systems": {}}
    unseen = [r for r in records if not r["prompt_seen_in_train"]]
    for s in systems:
        key = f"hyp_{s}"
        refs = [r["text"] for r in records]
        hyps = [r[key] for r in records]
        out["systems"][s] = {
            "label": SYSTEMS[s],
            "wer": wer(refs, hyps),
            "cer": cer(refs, hyps),
            "wer_unseen_prompts": wer([r["text"] for r in unseen], [r[key] for r in unseen]) if unseen else None,
            "by_dataset": grouped_wer(records, key, "dataset"),
            "by_speaker": grouped_wer(records, key, "speaker"),
            "by_severity": grouped_wer(records, key, "severity"),
        }
    out["unseen_prompt_utterances"] = len(unseen)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--split", default="test")
    ap.add_argument("--datasets", default="torgo,uaspeech")
    ap.add_argument("--whisper", default="checkpoints/whisper-dysarthric")
    ap.add_argument("--wav2vec2", default="checkpoints/wav2vec2-dysarthric")
    ap.add_argument("--lm", default="gpt2", help="Causal LM for rescoring; '' to disable")
    ap.add_argument("--generative-lm", default="", help="e.g. Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--vocab", default="data/uaspeech_vocab.txt", help="UA-Speech closed vocabulary")
    ap.add_argument("--tune", action="store_true", help="Tune correction weights on the val split first")
    ap.add_argument("--weights", default="results/correction_weights.json")
    ap.add_argument("--tag", default="finetuned")
    ap.add_argument("--n-best", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, help="Evaluate only the first N utterances (smoke test)")
    args = ap.parse_args()

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    vocab_path = Path(args.vocab)
    args.vocab_words = vocab_path.read_text(encoding="utf-8").split("\n") if vocab_path.exists() else []
    vocab = Vocabulary(args.vocab_words) if args.vocab_words else None
    results_dir = ROOT / "results"

    weights_path = Path(args.weights)
    if args.tune:
        val_rows = read_manifest(args.manifest, "val", datasets)[: args.limit]
        val = decode_split(val_rows, args, results_dir / f"hyps_{args.tag}_val.jsonl")
        print(f"Tuning correction weights on {len(val)} validation utterances "
              f"({len({r['speaker'] for r in val})} held-out speakers)...")
        weights, val_wer = tune_weights(val, vocab=vocab)
        weights_path.parent.mkdir(parents=True, exist_ok=True)
        weights_path.write_text(json.dumps({"weights": weights.to_dict(), "val_wer": val_wer}, indent=2))
        print(f"  best weights {weights.to_dict()}  val WER {val_wer:.3f} -> {weights_path}")
    else:
        weights = load_weights(weights_path)

    rows = read_manifest(args.manifest, args.split, datasets)[: args.limit]
    if not rows:
        sys.exit(f"No rows for split={args.split} datasets={datasets} in {args.manifest}")
    records = decode_split(rows, args, results_dir / f"hyps_{args.tag}_{args.split}.jsonl")

    generative = None
    systems = ["whisper", "wav2vec2", "fused_lm"]
    if args.generative_lm:
        from dysarthria.correction import GenerativeCorrector
        generative = GenerativeCorrector(args.generative_lm)
        systems.append("generative")
    apply_systems(records, weights, vocab, generative)

    summary = summarise(records, systems)
    summary.update({
        "tag": args.tag, "split": args.split, "datasets": datasets,
        "speakers": sorted({r["speaker"] for r in records}),
        "whisper_model": resolve_model(args.whisper, args.whisper)[0],
        "wav2vec2_model": resolve_model(args.wav2vec2, args.wav2vec2)[0],
        "lm": args.lm, "weights": weights.to_dict(),
        "created": time.strftime("%Y-%m-%d %H:%M"),
    })
    results_dir.mkdir(exist_ok=True)
    (results_dir / f"eval_{args.tag}.json").write_text(json.dumps(summary, indent=2))
    with (results_dir / f"eval_{args.tag}_utterances.csv").open("w", newline="", encoding="utf-8") as fh:
        cols = ["utt_id", "dataset", "speaker", "severity", "prompt_seen_in_train", "text"] + [f"hyp_{s}" for s in systems]
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(records)

    print(f"\n{args.split} set: {len(records)} utterances from unseen speakers {', '.join(summary['speakers'])}")
    print(f"{'system':45s} {'WER':>7s} {'CER':>7s} {'WER unseen-text':>16s}")
    for s, v in summary["systems"].items():
        un = f"{v['wer_unseen_prompts']:.3f}" if v["wer_unseen_prompts"] is not None else "n/a"
        print(f"{v['label']:45s} {v['wer']:7.3f} {v['cer']:7.3f} {un:>16s}")
    best = min(summary["systems"], key=lambda s: summary["systems"][s]["wer"])
    print(f"\nPer speaker ({SYSTEMS[best]}):")
    for spk, v in summary["systems"][best]["by_speaker"].items():
        print(f"  {spk:6s} WER {v['wer']:.3f}  ({v['utterances']} utts)")
    print(f"\nSaved results/eval_{args.tag}.json")


if __name__ == "__main__":
    main()
