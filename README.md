# Dysarthric Speech Reconstruction

Turns dysarthric (slurred) speech into clear synthetic speech, using software only:

```
audio ─► Whisper (fine-tuned) ──┐ n-best
      └► Wav2Vec2 (fine-tuned) ─┤ n-best ─► LM correction ─► SpeechT5 ─► HiFi-GAN ─► clear speech
                                 (fusion + GPT-2 rescoring,
                                  vocab snap, optional LLM repair)
```

Accuracy is measured as **word error rate on speakers never seen in training**.

## Quick start (Windows)

1. Double-click **`setup.bat`** once. It creates `.venv`, installs everything and downloads the models (about 1.5 GB; it retries if the connection drops).
2. Double-click **`run_app.bat`**. The app opens at http://localhost:8501. It runs offline, so internet drops can't break it.

Until the models are fine-tuned (section 4), the app uses the base pretrained models and shows a warning.

**GPU:** your NVIDIA driver must support CUDA 12 (driver version 528 or newer) for the GPU build of PyTorch. Update the driver from nvidia.com, then run `setup.bat gpu`. Without that, everything runs on the CPU: the app works (about 5–10 s per clip), but training is too slow, so train on Colab instead.

## Layout

| Path | What it does |
|---|---|
| `dysarthria/data/` | TORGO and UA-Speech scanners, manifest CSV, speaker-independent splits |
| `dysarthria/asr/` | Whisper n-best (beam search), Wav2Vec2 n-best (CTC prefix beam search) |
| `dysarthria/correction.py` | n-best fusion, causal-LM rescoring, UA-Speech vocabulary snapping, guarded generative correction, weight tuning |
| `dysarthria/tts.py` | SpeechT5 + `microsoft/speecht5_hifigan` vocoder, default or reference-derived speaker x-vector |
| `dysarthria/metrics.py` | Corpus-level WER and CER, broken down per group |
| `scripts/prepare_data.py` | Builds `data/manifest.csv` with train/val/test speaker splits |
| `scripts/train_whisper.py`, `scripts/train_wav2vec2.py` | Fine-tuning with the Hugging Face Trainer |
| `scripts/evaluate.py` | Tunes the correction weights on val speakers, scores test speakers |
| `app.py` | Streamlit app: record or upload audio, inspect each stage, edit the text, listen and download |

## 1. Get the data

- **TORGO**: free download from the University of Toronto TORGO page. Extract all the speaker tarballs (F, FC, M, MC) into one folder.
- **UA-Speech**: available on request from the University of Illinois under a licence agreement. You need `audio/` and `doc/speaker_wordlist.xls`.

Both corpora have their own licence terms; check them before sharing models trained on them.

## 2. Install

Python 3.11 or newer. Install PyTorch for your GPU first, then the rest:

```powershell
python -m venv .venv
```
```powershell
.venv\Scripts\Activate.ps1
```
```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu124
```
```powershell
pip install -r requirements.txt
```

Models download from the Hugging Face Hub on first use.

## 3. Build the manifest

```powershell
python scripts/prepare_data.py --torgo D:\data\TORGO --uaspeech D:\data\UASpeech --out data/manifest.csv
```

Default held-out speakers (chosen to span severity levels; override with `--torgo-test`, `--uaspeech-val`, etc.):

| | test (unseen) | val (unseen, used for tuning and checkpoint selection) |
|---|---|---|
| TORGO | F03, M05, M01 | M03 |
| UA-Speech | M04, M07, F04, M08 | F02, M09 |

Everyone else, including all control speakers, is used for training. The script refuses to build a split that shares a speaker between train, val and test. In val and test, each prompt is kept on one microphone only, so no utterance is scored twice. UA-Speech uses channel M5 by default (`--uaspeech-mics`).

## 4. Fine-tune

```powershell
python scripts/train_whisper.py --model openai/whisper-base --epochs 5
```
```powershell
python scripts/train_wav2vec2.py --model facebook/wav2vec2-base-960h --epochs 10 --lr 3e-5
```

Checkpoints go to `checkpoints/whisper-dysarthric` and `checkpoints/wav2vec2-dysarthric`. The best one is chosen by validation WER on held-out speakers. Training uses speed perturbation (0.9×/1.1×) unless you pass `--no-augment`.

**On a 4 GB GPU (e.g. GTX 1650):** `whisper-base` with `--batch-size 4 --grad-accum 4` fits with fp16. For `whisper-small`, add `--freeze-encoder --gradient-checkpointing --batch-size 2 --grad-accum 8`. For Wav2Vec2 use `--batch-size 2 --grad-accum 8`. If memory is still short, add `--max-train-samples` for a first run, or train on Colab or a cloud GPU and copy the checkpoint folders back.

## 5. Evaluate on unseen speakers

```powershell
python scripts/evaluate.py --tune
```

This tunes the fusion and LM weights on the val speakers, saves them to `results/correction_weights.json`, and then reports for the test speakers:

- WER and CER for Whisper alone, Wav2Vec2 alone, and the fused + LM-corrected output
- WER on test utterances whose **text** also never appears in training. TORGO prompts and UA-Speech words repeat across speakers, so the main WER uses unseen voices but partly familiar text.
- breakdowns by speaker, severity / intelligibility band, and dataset

To measure what fine-tuning gained, run the same evaluation on the base models:

```powershell
python scripts/evaluate.py --tag baseline --whisper openai/whisper-base --wav2vec2 facebook/wav2vec2-base-960h
```

Add `--generative-lm Qwen/Qwen2.5-0.5B-Instruct` to also score the LLM-repair stage. Results go to `results/eval_<tag>.json` (shown in the app) and `results/eval_<tag>_utterances.csv`.

## 6. Run the app

```powershell
streamlit run app.py
```

Record or upload speech, then press **Reconstruct**. The app shows both n-best lists, the scored candidates, the corrected text (which you can edit), and the synthesised audio with before/after spectrograms. Enter a reference transcript to see the WER of each stage. The **Evaluation** tab charts the saved results. If no fine-tuned checkpoint exists, the app falls back to the base models and shows a warning.

## Design notes

- **Why two ASR models:** Whisper has a strong built-in language prior but can produce fluent text that wasn't said. CTC Wav2Vec2 stays closer to the acoustics. When both models rank the same candidate highly, it is more likely to be right, and the fusion score rewards that.
- **Isolated words:** UA-Speech has a closed vocabulary, so a sentence-level LM adds little. Hypotheses are instead snapped to the nearest vocabulary word, with a penalty based on edit distance.
- **Generative correction is guarded:** the instruction-tuned LM's rewrite is accepted only if it changes at most a third of the words. This lets it fix near-misses without replacing what the person said.
- **Voice:** the default output voice is a CMU ARCTIC speaker. *Speak in a voice derived from the input* builds an x-vector from the recording. Only use it with the speaker's consent.
- **Keep the speaker in control:** corrected text is a best guess and can be wrong in ways that sound fluent. The app lets the user edit the text before it is spoken.

## Tests

```powershell
python -m pytest -q tests
```

The unit tests cover text normalisation, WER, the CTC beam search (including a check that path probabilities sum to 1), fusion and rescoring, vocabulary snapping, weight tuning, both dataset scanners on synthetic folder trees, and speaker independence of the splits.
