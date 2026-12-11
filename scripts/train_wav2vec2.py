"""Fine-tune Wav2Vec2 (CTC) on the training speakers of TORGO + UA-Speech.

    python scripts/train_wav2vec2.py --model facebook/wav2vec2-base-960h \
        --output checkpoints/wav2vec2-dysarthric --lr 3e-5

Starting from an English CTC checkpoint keeps its character vocabulary
(upper-case letters, apostrophe and '|' as word boundary), so no new
tokenizer is needed.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import Trainer, TrainingArguments, Wav2Vec2ForCTC, Wav2Vec2Processor  # noqa: E402

from dysarthria.metrics import wer  # noqa: E402
from dysarthria.training import ManifestDataset, common_args, load_splits, resume_from  # noqa: E402


@dataclass
class CTCCollator:
    processor: Wav2Vec2Processor

    def __call__(self, features):
        batch = self.processor.feature_extractor.pad(
            [{"input_values": f["input_values"]} for f in features], padding=True, return_tensors="pt")
        labels = self.processor.tokenizer.pad(
            [{"input_ids": f["labels"]} for f in features], padding=True, return_tensors="pt")
        batch["labels"] = labels["input_ids"].masked_fill(labels.attention_mask.ne(1), -100)
        return batch


def main() -> None:
    ap = common_args(__doc__, "facebook/wav2vec2-base-960h", "checkpoints/wav2vec2-dysarthric")
    ap.set_defaults(lr=3e-5, batch_size=4, grad_accum=4)
    args = ap.parse_args()

    processor = Wav2Vec2Processor.from_pretrained(args.model)
    model = Wav2Vec2ForCTC.from_pretrained(
        args.model, ctc_loss_reduction="mean", ctc_zero_infinity=True,
        pad_token_id=processor.tokenizer.pad_token_id)
    model.freeze_feature_encoder()
    model.gradient_checkpointing_enable()

    def transform(audio, text):
        values = processor.feature_extractor(audio, sampling_rate=16_000).input_values[0]
        return {"input_values": values, "labels": processor.tokenizer(text.upper()).input_ids}

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    train_rows, val_rows = load_splits(args.manifest, datasets, args.max_train_samples, args.max_eval_samples)
    print(f"train: {len(train_rows)} utts, val: {len(val_rows)} utts (held-out speakers)")

    def compute_metrics(pred):
        ids = np.argmax(pred.predictions, axis=-1)
        label_ids = pred.label_ids.copy()
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        hyps = processor.batch_decode(ids)
        refs = processor.batch_decode(label_ids, group_tokens=False)
        return {"wer": wer(refs, hyps)}

    fp16 = torch.cuda.is_available() and not args.no_fp16
    training_args = TrainingArguments(
        output_dir=args.output,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_steps=args.warmup_steps,
        num_train_epochs=args.epochs,
        fp16=fp16,
        eval_strategy="steps" if val_rows else "no",
        eval_steps=args.eval_steps,
        save_steps=args.eval_steps,
        save_total_limit=args.save_total_limit,
        logging_steps=50,
        load_best_model_at_end=bool(val_rows),
        metric_for_best_model="wer",
        greater_is_better=False,
        dataloader_num_workers=args.workers,
        remove_unused_columns=False,
        report_to="none",
        seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ManifestDataset(train_rows, transform, augment=not args.no_augment),
        eval_dataset=ManifestDataset(val_rows, transform) if val_rows else None,
        data_collator=CTCCollator(processor),
        compute_metrics=compute_metrics,
        processing_class=processor.feature_extractor,
    )
    trainer.train(resume_from_checkpoint=resume_from(args.output, args.resume))
    trainer.save_model(args.output)
    processor.save_pretrained(args.output)
    if val_rows:
        print("final validation:", trainer.evaluate())
    print(f"Saved fine-tuned Wav2Vec2 to {args.output}")


if __name__ == "__main__":
    main()
