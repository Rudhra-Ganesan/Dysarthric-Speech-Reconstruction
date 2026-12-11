"""Fine-tune Whisper on the training speakers of TORGO + UA-Speech.

    python scripts/train_whisper.py --model openai/whisper-base --output checkpoints/whisper-dysarthric

On a 4 GB GPU use whisper-base (or whisper-small with --freeze-encoder and
--batch-size 2). Validation WER is on held-out speakers, and the best
checkpoint by that WER is kept.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from transformers import (  # noqa: E402
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

from dysarthria.metrics import wer  # noqa: E402
from dysarthria.training import ManifestDataset, common_args, load_splits, resume_from  # noqa: E402


@dataclass
class WhisperCollator:
    processor: WhisperProcessor
    decoder_start_token_id: int

    def __call__(self, features):
        inputs = self.processor.feature_extractor.pad(
            [{"input_features": f["input_features"]} for f in features], return_tensors="pt")
        labels_batch = self.processor.tokenizer.pad(
            [{"input_ids": f["labels"]} for f in features], return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        # The model prepends the start token itself; drop it if the tokenizer added it.
        if (labels[:, 0] == self.decoder_start_token_id).all():
            labels = labels[:, 1:]
        inputs["labels"] = labels
        return inputs


def main() -> None:
    ap = common_args(__doc__, "openai/whisper-base", "checkpoints/whisper-dysarthric")
    ap.add_argument("--freeze-encoder", action="store_true", help="Train only the decoder (saves memory)")
    ap.add_argument("--gradient-checkpointing", action="store_true")
    args = ap.parse_args()

    processor = WhisperProcessor.from_pretrained(args.model, language="english", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(args.model)
    model.generation_config.language = "en"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.config.forced_decoder_ids = None
    if args.freeze_encoder:
        model.freeze_encoder()
    if args.gradient_checkpointing:
        model.config.use_cache = False

    def transform(audio, text):
        feats = processor.feature_extractor(audio, sampling_rate=16_000).input_features[0]
        return {"input_features": feats, "labels": processor.tokenizer(text).input_ids}

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    train_rows, val_rows = load_splits(args.manifest, datasets, args.max_train_samples, args.max_eval_samples)
    print(f"train: {len(train_rows)} utts, val: {len(val_rows)} utts (held-out speakers)")
    train_ds = ManifestDataset(train_rows, transform, augment=not args.no_augment)
    val_ds = ManifestDataset(val_rows, transform)

    def compute_metrics(pred):
        label_ids = pred.label_ids.copy()
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        hyps = processor.batch_decode(pred.predictions, skip_special_tokens=True)
        refs = processor.batch_decode(label_ids, skip_special_tokens=True)
        return {"wer": wer(refs, hyps)}

    fp16 = torch.cuda.is_available() and not args.no_fp16
    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_steps=args.warmup_steps,
        num_train_epochs=args.epochs,
        gradient_checkpointing=args.gradient_checkpointing,
        fp16=fp16,
        eval_strategy="steps" if val_rows else "no",
        eval_steps=args.eval_steps,
        save_steps=args.eval_steps,
        save_total_limit=args.save_total_limit,
        logging_steps=50,
        predict_with_generate=True,
        generation_max_length=128,
        load_best_model_at_end=bool(val_rows),
        metric_for_best_model="wer",
        greater_is_better=False,
        dataloader_num_workers=args.workers,
        remove_unused_columns=False,
        report_to="none",
        seed=args.seed,
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds if val_rows else None,
        data_collator=WhisperCollator(processor, model.config.decoder_start_token_id),
        compute_metrics=compute_metrics,
        processing_class=processor.feature_extractor,
    )
    trainer.train(resume_from_checkpoint=resume_from(args.output, args.resume))
    trainer.save_model(args.output)
    processor.save_pretrained(args.output)
    if val_rows:
        print("final validation:", trainer.evaluate())
    print(f"Saved fine-tuned Whisper to {args.output}")


if __name__ == "__main__":
    main()
