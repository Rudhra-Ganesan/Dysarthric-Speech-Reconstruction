"""Streamlit front end:  streamlit run app.py"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import streamlit as st

from dysarthria.audio import SAMPLE_RATE, load_audio, to_wav_bytes
from dysarthria.correction import Vocabulary
from dysarthria.metrics import wer
from dysarthria.pipeline import CHECKPOINT_PROBLEMS, ROOT, PipelineConfig, ReconstructionPipeline

st.set_page_config(page_title="Dysarthric Speech Reconstruction", layout="wide")

VOCAB_FILE = ROOT / "data" / "uaspeech_vocab.txt"
RESULTS_DIR = ROOT / "results"


@st.cache_resource(show_spinner="Loading models (first run downloads them)...")
def get_pipeline(whisper: str, wav2vec2: str, lm: str, generative_lm: str) -> ReconstructionPipeline:
    cfg = PipelineConfig(whisper=whisper, wav2vec2=wav2vec2, lm=lm or None, generative_lm=generative_lm or None)
    return ReconstructionPipeline(cfg)


@st.cache_resource
def get_vocab() -> Vocabulary | None:
    if VOCAB_FILE.exists():
        return Vocabulary(VOCAB_FILE.read_text(encoding="utf-8").split("\n"))
    return None


def spectrogram_figure(audio: np.ndarray, title: str):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 2.2))
    if audio.size > 512:
        # tiny noise floor so digital silence does not produce log(0) warnings
        audio = audio + 1e-6 * np.random.default_rng(0).standard_normal(audio.size).astype(np.float32)
        ax.specgram(audio, NFFT=512, Fs=SAMPLE_RATE, noverlap=384, cmap="magma")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("seconds")
    ax.set_ylabel("Hz")
    fig.tight_layout()
    return fig


def hyp_table(hyps):
    return [{"rank": h.rank + 1, "hypothesis": h.text or "(empty)", "score": round(h.score, 3)} for h in hyps]


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Models")
    whisper_path = st.text_input("Whisper checkpoint", "checkpoints/whisper-dysarthric")
    w2v_path = st.text_input("Wav2Vec2 checkpoint", "checkpoints/wav2vec2-dysarthric")
    lm_name = st.text_input("Rescoring LM", "gpt2", help="Hugging Face causal LM; empty disables LM rescoring")
    use_gen = st.checkbox("Generative LM correction", value=False,
                          help="An instruction-tuned LM repairs the best hypothesis; changes are capped")
    gen_name = st.text_input("Generative LM", "Qwen/Qwen2.5-0.5B-Instruct", disabled=not use_gen)
    st.header("Options")
    vocab = get_vocab()
    word_mode = st.checkbox("Isolated-word mode (UA-Speech vocabulary)", value=False, disabled=vocab is None,
                            help="Snap the result to the closed UA-Speech word list"
                            + ("" if vocab else " - run prepare_data.py with --uaspeech first"))
    clone = st.checkbox("Speak in a voice derived from the input", value=False,
                        help="Uses an x-vector of the input recording. Only with the speaker's consent.")

try:
    pipe = get_pipeline(whisper_path, w2v_path, lm_name, gen_name if use_gen else "")
except Exception as exc:
    st.error(f"Could not load the models: {type(exc).__name__}: {exc}")
    st.info("If a model name was changed in the sidebar, check its spelling. If this is the first run, "
            "models are downloaded from the internet: check the connection, then run "
            "`python scripts/download_models.py` once (it retries until everything is downloaded), "
            "and restart the app with run_app.bat.")
    st.stop()


def synthesize(text: str, audio_in: np.ndarray, clone_voice: bool) -> None:
    try:
        with st.spinner("Synthesising with SpeechT5 + HiFi-GAN..."):
            st.session_state["output_audio"] = pipe.speak(text, audio_in if clone_voice else None)
        st.session_state["voice_note"] = pipe.tts.last_voice_note
    except Exception as exc:
        st.session_state.pop("output_audio", None)
        st.error(f"Speech synthesis failed: {type(exc).__name__}: {exc}")

st.title("Dysarthric Speech Reconstruction")
st.caption("Whisper + Wav2Vec2 recognition → language-model correction → SpeechT5 + HiFi-GAN speech")
if not (pipe.whisper_finetuned and pipe.wav2vec2_finetuned):
    missing = [n for n, ok in (("Whisper", pipe.whisper_finetuned), ("Wav2Vec2", pipe.wav2vec2_finetuned)) if not ok]
    st.warning(f"Not trained on dysarthric speech yet: the {' and '.join(missing)} model"
               f"{'s are' if len(missing) > 1 else ' is'} the original version, which learned only from "
               "typical speech, so slurred words are often misheard. To fix this, run "
               "`colab/train_on_colab.ipynb` in Google Colab and unzip the `dysarthria_models.zip` it "
               "produces into this project folder.")
for folder, problem in CHECKPOINT_PROBLEMS.items():
    st.error(f"The trained model in `{folder}` is incomplete and was skipped: {problem}. "
             "The Colab save or the download was cut off. Open the updated "
             "`colab/train_on_colab.ipynb` in Colab and choose Run all (finished work is reused), "
             "then download `dysarthria_models.zip` again.")

tab_run, tab_eval, tab_about = st.tabs(["Reconstruct", "Evaluation (unseen speakers)", "How it works"])

# --------------------------------------------------------------- reconstruct
with tab_run:
    col_in, col_ref = st.columns([2, 1])
    with col_in:
        recorded = st.audio_input("Record speech") if hasattr(st, "audio_input") else None
        uploaded = st.file_uploader("...or upload a recording", type=["wav", "flac", "ogg", "mp3"])
    with col_ref:
        reference = st.text_input("Reference transcript (optional)",
                                  help="If you know what was said, WER is shown for each stage")

    source = recorded or uploaded
    audio = None
    if source is not None:
        try:
            audio = load_audio(source.getvalue())
        except Exception as exc:
            st.error(f"Could not read this audio file ({type(exc).__name__}). "
                     "Try a WAV or FLAC file, or record directly.")
    if audio is not None and audio.size < 1600:
        st.warning("The recording is too short (under 0.1 s). Please record again.")
        audio = None
    if audio is not None:
        st.audio(to_wav_bytes(audio), format="audio/wav")
        if audio.size > 30 * SAMPLE_RATE:
            st.info("Only the first 30 seconds are used.")
            audio = audio[: 30 * SAMPLE_RATE]
        if st.button("Reconstruct", type="primary"):
            try:
                with st.spinner("Recognising and correcting..."):
                    res = pipe.recognise(audio, vocab=vocab if word_mode else None)
            except Exception as exc:
                st.error(f"Recognition failed: {type(exc).__name__}: {exc}")
            else:
                st.session_state["result"] = res
                st.session_state["input_audio"] = audio
                st.session_state["edited"] = res.text
                st.session_state.pop("output_audio", None)
                if res.text:
                    synthesize(res.text, audio, clone)
                else:
                    st.warning("No words were recognised in this recording.")

    res = st.session_state.get("result")
    if res is not None:
        audio_in = st.session_state["input_audio"]
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Whisper n-best")
            st.dataframe(hyp_table(res.whisper), hide_index=True, width="stretch")
        with c2:
            st.subheader("Wav2Vec2 n-best")
            st.dataframe(hyp_table(res.wav2vec2), hide_index=True, width="stretch")

        st.subheader("Language-model correction")
        st.caption(f"Method: {res.correction.method}. Top fused candidates:")
        st.dataframe([{"candidate": c.text or "(empty)", "total": round(c.total, 2), "LM log-prob": round(c.lm, 2),
                       **{f"P({k})": round(v, 2) for k, v in c.am.items()},
                       "snapped from": c.snapped_from or ""} for c in res.correction.candidates[:8]],
                     hide_index=True, width="stretch")

        if reference:
            stages = {"Whisper top-1": res.whisper[0].text if res.whisper else "",
                      "Wav2Vec2 top-1": res.wav2vec2[0].text if res.wav2vec2 else "",
                      "Fused + LM": res.correction.rescored_text,
                      "Final": res.correction.text}
            st.table([{"stage": k, "text": v, "WER": f"{wer(reference, v):.2f}"} for k, v in stages.items()])

        st.subheader("Clear speech")
        edited = st.text_area("Text to speak (edit if needed)", key="edited")
        if st.button("Speak edited text"):
            if edited.strip():
                synthesize(edited, audio_in, clone)
            else:
                st.warning("There is no text to speak.")
        out = st.session_state.get("output_audio")
        if out is not None and out.size:
            if st.session_state.get("voice_note"):
                st.info(st.session_state["voice_note"])
            wav = to_wav_bytes(out)
            st.audio(wav, format="audio/wav")
            st.download_button("Download WAV", wav, "reconstructed.wav", "audio/wav")
            import matplotlib.pyplot as plt
            s1, s2 = st.columns(2)
            for col, sig, title in ((s1, audio_in, "Input (dysarthric)"), (s2, out, "Reconstructed")):
                fig = spectrogram_figure(sig, title)
                col.pyplot(fig)
                plt.close(fig)
        st.caption("Timings: " + ", ".join(f"{k} {v:.2f}s" for k, v in res.timings.items()))

# ---------------------------------------------------------------- evaluation
with tab_eval:
    files = sorted(RESULTS_DIR.glob("eval_*.json"))
    if not files:
        st.info("No evaluation results yet. Run `python scripts/evaluate.py --tune` after training.")
    else:
        chosen = st.selectbox("Results file", files, format_func=lambda p: p.name)
        data = json.loads(Path(chosen).read_text())
        st.write(f"**{data['split']}** split, {data['utterances']} utterances from speakers never seen in "
                 f"training: {', '.join(data['speakers'])} ({data['unseen_prompt_utterances']} of them "
                 f"with text that also never appears in training). Created {data.get('created', '')}.")
        st.dataframe([{"system": v["label"], "WER": round(v["wer"], 4), "CER": round(v["cer"], 4),
                       "WER (unseen text)": None if v["wer_unseen_prompts"] is None else round(v["wer_unseen_prompts"], 4)}
                      for v in data["systems"].values()], hide_index=True, width="stretch")
        group = st.radio("Break down by", ["by_speaker", "by_severity", "by_dataset"], horizontal=True,
                         format_func=lambda g: g.replace("by_", ""))
        import pandas as pd
        table = pd.DataFrame({v["label"]: {g: x["wer"] for g, x in v[group].items()}
                              for v in data["systems"].values()})
        st.bar_chart(table)
        st.dataframe(table.round(3), width="stretch")
        st.caption(f"Whisper: {data['whisper_model']} · Wav2Vec2: {data['wav2vec2_model']} · "
                   f"LM: {data['lm']} · weights: {data['weights']}")

# --------------------------------------------------------------------- about
with tab_about:
    st.markdown("""
1. **Recognition.** A Whisper model and a Wav2Vec2 CTC model, both fine-tuned on TORGO and
   UA-Speech training speakers, each produce a 5-best list (beam search / CTC prefix beam search).
2. **Correction.** The two lists are pooled. Each candidate is scored by both acoustic models,
   a causal language model and a length bonus; the weights are tuned on held-out validation speakers.
   In isolated-word mode the result is snapped to the UA-Speech vocabulary. Optionally an
   instruction-tuned LM repairs the winner, but only if it changes at most a third of the words.
3. **Synthesis.** SpeechT5 turns the text into a mel spectrogram and a HiFi-GAN vocoder
   turns that into a waveform.

**Evaluation** uses speaker-independent splits: test speakers never appear in training or
validation. Because TORGO prompts and UA-Speech words repeat across speakers, WER is also
reported on test utterances whose text never occurs in training.

The corrected text is a best guess. It can be wrong in fluent-sounding ways, so the person
speaking should be able to check and edit it before it is spoken.
""")
