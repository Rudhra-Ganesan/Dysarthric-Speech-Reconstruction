"""Build colab/train_on_colab.ipynb: a self-contained notebook that fine-tunes both models on TORGO.

    python scripts/build_colab_notebook.py

The notebook carries this project's code inside it (as a base64 zip), so in Colab
you only open it and choose Runtime > Run all. Rebuild it after changing the code.
"""
from __future__ import annotations

import base64
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "colab" / "train_on_colab.ipynb"
CODE = sorted(ROOT.glob("dysarthria/**/*.py")) + [
    ROOT / "scripts" / n for n in ("prepare_data.py", "train_whisper.py", "train_wav2vec2.py", "evaluate.py")
] + [ROOT / "requirements.txt"]


def code_zip_b64() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in CODE:
            zf.write(p, p.relative_to(ROOT).as_posix())
    return base64.b64encode(buf.getvalue()).decode()


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


CELLS = [
    md("""
# Fine-tune Whisper + Wav2Vec2 on dysarthric speech (TORGO)

**How to run**
1. **Runtime → Change runtime type → T4 GPU → Save.**
2. **Runtime → Run all.** Allow Google Drive access when asked (progress and results are saved there).
3. Wait about 3–4 hours. If Colab disconnects, run all again: finished steps are skipped and training resumes from its last checkpoint.
4. At the end, download **`dysarthria_models.zip`** from Google Drive (folder `dysarthria_training`) and unzip it into the project folder on your PC, so that `checkpoints\\` and `results\\` sit next to `app.py`. Restart `run_app.bat`: the warning disappears and the app uses the fine-tuned models.

Test speakers (F03, M05, M01) and the validation speaker (M03) are never used for training, so the reported WER is on unseen voices.
"""),
    code("""
# 1. Check the GPU
import torch, subprocess
assert torch.cuda.is_available(), "No GPU: choose Runtime > Change runtime type > T4 GPU, then Run all again."
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
"""),
    code("""
# 2. Google Drive keeps checkpoints and results if the session ends
from google.colab import drive
drive.mount("/content/drive")
from pathlib import Path
DRIVE = Path("/content/drive/MyDrive/dysarthria_training")
(DRIVE / "checkpoints").mkdir(parents=True, exist_ok=True)
print("Saving to", DRIVE)
"""),
    code("""
# 3. Unpack the project code (embedded in this notebook)
import base64, io, zipfile, os
CODE_ZIP = "__CODE_ZIP__"
PROJECT = Path("/content/project")
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE_ZIP))).extractall(PROJECT)
os.chdir(PROJECT)
print(sorted(str(p.relative_to(PROJECT)) for p in PROJECT.rglob("*.py")))
"""),
    code("""
# 4. Install packages (Colab already has PyTorch)
!pip install -q "transformers>=4.56" "accelerate>=0.34" soundfile xlrd sentencepiece
!apt-get -qq install -y lbzip2 > /dev/null
"""),
    code("""
# 5. Download and extract TORGO (9.6 GB, University of Toronto)
TORGO = Path("/content/TORGO")
ARCH = Path("/content/torgo_archives"); ARCH.mkdir(exist_ok=True)
URL = "http://www.cs.toronto.edu/~complingweb/data/TORGO/"
for part in ["F", "M", "FC", "MC"]:
    done = TORGO / f".{part}.done"
    if done.exists():
        print(part, "already extracted"); continue
    !wget -q -c --tries=20 --retry-connrefused -O {ARCH}/{part}.tar.bz2 {URL}{part}.tar.bz2
    TORGO.mkdir(exist_ok=True)
    !tar -I lbzip2 -xf {ARCH}/{part}.tar.bz2 -C {TORGO}
    !rm -f {ARCH}/{part}.tar.bz2
    done.touch(); print(part, "extracted")
!du -sh {TORGO}
"""),
    code("""
# 6. Build the speaker-independent manifest
!python scripts/prepare_data.py --torgo {TORGO} --out data/manifest.csv
"""),
    code("""
# 7. Fine-tune Whisper-small (about 1.5-2.5 h on a T4)
import sys; sys.path.insert(0, str(PROJECT))
from dysarthria.checkpoint_check import checkpoint_problem
W_OUT = DRIVE / "checkpoints" / "whisper-dysarthric"
if checkpoint_problem(W_OUT) is None:
    print("Whisper already fine-tuned:", W_OUT)
else:
    !python scripts/train_whisper.py --manifest data/manifest.csv --model openai/whisper-small \\
        --output "{W_OUT}" --epochs 3 --batch-size 16 --grad-accum 1 --lr 1e-5 \\
        --warmup-steps 300 --eval-steps 500 --max-eval-samples 300 --save-total-limit 1 --resume
"""),
    code("""
# 8. Fine-tune Wav2Vec2 (about 45-75 min on a T4)
V_OUT = DRIVE / "checkpoints" / "wav2vec2-dysarthric"
if checkpoint_problem(V_OUT) is None:
    print("Wav2Vec2 already fine-tuned:", V_OUT)
else:
    !python scripts/train_wav2vec2.py --manifest data/manifest.csv --model facebook/wav2vec2-base-960h \\
        --output "{V_OUT}" --epochs 15 --batch-size 8 --grad-accum 2 --lr 5e-5 \\
        --warmup-steps 500 --eval-steps 1000 --max-eval-samples 300 --save-total-limit 1 --resume
"""),
    code("""
# 9. Word error rate on unseen speakers: fine-tuned vs. original models
!python scripts/evaluate.py --manifest data/manifest.csv --datasets torgo --tune --tag finetuned \\
    --whisper "{W_OUT}" --wav2vec2 "{V_OUT}"
!python scripts/evaluate.py --manifest data/manifest.csv --datasets torgo --tune --tag baseline \\
    --whisper openai/whisper-small --wav2vec2 facebook/wav2vec2-base-960h \\
    --weights results/correction_weights_baseline.json
"""),
    code("""
# 10. Package everything for your PC -> Drive/dysarthria_training/dysarthria_models.zip
import json, shutil, zipfile
for out in (W_OUT, V_OUT):
    problem = checkpoint_problem(out)
    assert problem is None, f"{out} is incomplete ({problem}). Run steps 7 and 8 again; they resume."
zpath = Path("/content/dysarthria_models.zip")  # build locally first, then copy to Drive
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as zf:
    for name, src in [("whisper-dysarthric", W_OUT), ("wav2vec2-dysarthric", V_OUT)]:
        for f in src.iterdir():
            if f.is_file():  # final model only, not the training checkpoints
                zf.write(f, f"checkpoints/{name}/{f.name}")
    for f in Path("results").glob("*.json"):
        zf.write(f, f"results/{f.name}")
    for f in Path("results").glob("*_utterances.csv"):
        zf.write(f, f"results/{f.name}")
with zipfile.ZipFile(zpath) as zf:
    assert zf.testzip() is None, "zip check failed, run this cell again"
shutil.copy(zpath, DRIVE / "dysarthria_models.zip")
shutil.copytree("results", DRIVE / "results", dirs_exist_ok=True)
size = (DRIVE / "dysarthria_models.zip").stat().st_size / 1e9
print(f"Done: Drive/dysarthria_training/dysarthria_models.zip ({size:.2f} GB)")
print(f"Before downloading, wait until Google Drive shows this file as about {size:.2f} GB.")
for tag in ["baseline", "finetuned"]:
    r = json.loads(Path(f"results/eval_{tag}.json").read_text())
    print(tag, {k: round(v["wer"], 3) for k, v in r["systems"].items()})
"""),
]


def main() -> None:
    nb = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                     "kernelspec": {"name": "python3", "display_name": "Python 3"}},
        "cells": CELLS,
    }
    payload = code_zip_b64()
    for cell in nb["cells"]:
        cell["source"] = [line.replace("__CODE_ZIP__", payload) for line in cell["source"]]
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} KB, {len(CODE)} code files embedded)")


if __name__ == "__main__":
    main()
