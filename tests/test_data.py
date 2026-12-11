import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dysarthria.audio import load_audio, speed_perturb, to_mono_16k
from dysarthria.data import assign_splits, read_manifest, write_manifest
from dysarthria.data.splits import check_speaker_independence
from dysarthria.data.torgo import scan_torgo
from dysarthria.data.uaspeech import scan_uaspeech

SR = 16_000


def _wav(path: Path, seconds=0.2, sr=SR):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.zeros(int(seconds * sr), dtype=np.float32), sr)


@pytest.fixture
def torgo_root(tmp_path):
    root = tmp_path / "TORGO"
    prompts = {"0001": "The quick brown fox.", "0002": "input/images/a.jpg", "0003": "Yes"}
    for spk in ["F01", "F03", "M03", "FC01"]:
        sess = root / spk[0] / spk / "Session1"
        for pid, text in prompts.items():
            (sess / "prompts").mkdir(parents=True, exist_ok=True)
            (sess / "prompts" / f"{pid}.txt").write_text(text)
            for mic in ("headMic", "arrayMic"):
                _wav(sess / f"wav_{mic}" / f"{pid}.wav")
    (root / "M" / "M05" / "Session2" / "prompts").mkdir(parents=True)
    (root / "M" / "M05" / "Session2" / "prompts" / "0009.txt").write_text("A unique test sentence.")
    _wav(root / "M" / "M05" / "Session2" / "wav_headMic" / "0009.wav")
    return root


@pytest.fixture
def ua_root(tmp_path):
    root = tmp_path / "UASpeech"
    (root / "doc").mkdir(parents=True)
    (root / "doc" / "wordlist.csv").write_text("FILE NAME,WORD\nC1,Command\nD3,Three\nB2_UW10,Paragraph\n")
    for spk in ["M04", "F05", "CM01"]:
        for word in ["B1_C1", "B2_D3", "B2_UW10", "B3_XX9"]:
            for mic in ("M5", "M6"):
                _wav(root / "audio" / spk / f"{spk}_{word}_{mic}.wav")
    return root


def test_scan_torgo(torgo_root):
    rows = scan_torgo(torgo_root)
    speakers = {r.speaker for r in rows}
    assert speakers == {"F01", "F03", "M03", "FC01", "M05"}
    assert not any("jpg" in r.text for r in rows)
    fc = next(r for r in rows if r.speaker == "FC01")
    assert fc.severity == "control" and not fc.dysarthric
    assert next(r for r in rows if r.speaker == "F01").severity == "severe"
    assert len([r for r in rows if r.speaker == "F01"]) == 4  # 2 prompts x 2 mics


def test_scan_uaspeech(ua_root):
    rows = scan_uaspeech(ua_root, ua_root / "doc" / "wordlist.csv", mics=("M5",))
    assert {r.text for r in rows} == {"command", "three", "paragraph"}
    assert all(r.mic == "M5" for r in rows)
    m04 = next(r for r in rows if r.speaker == "M04")
    assert m04.severity == "very-low"
    assert next(r for r in rows if r.speaker == "CM01").severity == "control"


def test_splits_are_speaker_independent(torgo_root, ua_root, tmp_path):
    rows = scan_torgo(torgo_root) + scan_uaspeech(ua_root, ua_root / "doc" / "wordlist.csv", mics=("M5", "M6"))
    splits = {"torgo": {"test": ["F03", "M05"], "val": ["M03"]}, "uaspeech": {"test": ["M04"], "val": []}}
    rows = assign_splits(rows, splits)
    check_speaker_independence(rows)
    test = [r for r in rows if r.split == "test"]
    assert {r.speaker for r in test} == {"F03", "M05", "M04"}
    # one mic per prompt in eval splits, both mics kept in train
    assert len({r.prompt_key for r in test}) == len(test)
    assert len([r for r in rows if r.speaker == "F01"]) == 4
    # prompt overlap flag
    assert next(r for r in test if r.speaker == "M05").prompt_seen_in_train is False
    assert next(r for r in test if r.speaker == "F03").prompt_seen_in_train is True

    path = tmp_path / "m.csv"
    write_manifest(rows, path)
    back = read_manifest(path, split="test")
    assert len(back) == len(test) and isinstance(back[0].dysarthric, bool)


def test_overlapping_split_config_rejected():
    with pytest.raises(ValueError):
        assign_splits([], {"torgo": {"test": ["F01"], "val": ["F01"]}})


def test_audio_helpers(tmp_path):
    p = tmp_path / "a.wav"
    sf.write(p, np.random.uniform(-0.5, 0.5, (44_100, 2)).astype(np.float32), 44_100)
    a = load_audio(p)
    assert a.ndim == 1 and abs(len(a) - SR) <= 1
    assert len(speed_perturb(a, 1.1)) == pytest.approx(len(a) / 1.1, rel=0.01)
    assert len(to_mono_16k(np.zeros(8000), 8000)) == SR
