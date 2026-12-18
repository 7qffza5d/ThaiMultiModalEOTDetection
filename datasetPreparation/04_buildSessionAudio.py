# buildSessionAudio.py
"""Step 4a of dataset assembling: rebuild one continuous audio file per session
from the per-row HF clips, and write a manifest that says where each row lives
inside its session file.

Why: the TextGrid intervals are contiguous and the HF clip lengths match them
to within ~5 ms, so concatenating a session's clips in time order reproduces
the session recording. A model can then be given any window (the row alone, or
K seconds of preceding context) by slicing, with no duplicated audio.

Reads  labeled/*.csv  (needs: session, _split, _orig_index, start_time, end_time, duration)
Writes audio/<session>.flac   (native sample rate, mono, 16-bit)
       audio_manifest.csv     (one row per labeled row: where its audio sits)

Row lookup uses the PUBLISHED split ('_split') and '_orig_index' (position in
that split's HF dataset), NOT the reassigned 'split' column: S021, S079 and
S080 were moved between splits for the speaker-disjoint split, but their audio
still lives in the published one.

Gaps between rows (rows excluded earlier, e.g. S062's placeholder) are filled
with silence from the TIMESTAMPS, not from clip lengths, so per-clip rounding
cannot accumulate. Offsets in the manifest are the actual sample positions.

Usage:
  python buildSessionAudio.py --repo <hf_dataset_id> [--labeled labeled] [--out audio]
                              [--sessions S012 S023]   # optional: only these
  python buildSessionAudio.py --selftest
Needs: pip install soundfile  (and datasets, already in your env)
"""
import argparse
import glob
import io
import os
import re
import sys

import numpy as np
import pandas as pd
import soundfile as sf

try:
    from dotenv import load_dotenv
    load_dotenv()  # reads .env in the current working directory (or nearest parent)
except ImportError:
    raise SystemExit(
        "python-dotenv is required to load the .env file. Install it with:\n"
        "    pip install python-dotenv --break-system-packages"
    )

HF_TOKEN = os.getenv("HF_TOKEN")
if not HF_TOKEN:
    raise SystemExit(
        "No HF_TOKEN found. Add a line like the following to your .env file:\n"
        "    HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
    )

GAP_SILENCE_MIN_S = 0.02   # gaps shorter than this are rounding noise; ignore


def decode(audio_bytes):
    data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    if data.shape[1] > 1:
        data = data.mean(axis=1, keepdims=True)
        decode.warned_stereo = True
    return data[:, 0], sr


decode.warned_stereo = False


def build_session(df, get_audio_bytes, out_path):
    """df: one session's rows. get_audio_bytes(split, orig_index) -> encoded bytes.
    Writes out_path (FLAC). Returns (manifest_rows, native_sr, max_len_diff_s)."""
    df = df.sort_values("start_time", kind="stable").reset_index(drop=True)
    chunks, manifest, pos, sr0, prev_end, worst = [], [], 0, None, None, 0.0
    for r in df.to_dict("records"):  # (itertuples() would rename the underscore columns)
        data, sr = decode(get_audio_bytes(r["_split"], int(r["_orig_index"])))
        if sr0 is None:
            sr0 = sr
        elif sr != sr0:
            raise ValueError(f'{r["session"]}: mixed sample rates {sr0} and {sr}')
        if prev_end is not None:
            gap = r["start_time"] - prev_end
            if gap > GAP_SILENCE_MIN_S:
                n = int(round(gap * sr0))
                chunks.append(np.zeros(n, dtype="float32"))
                pos += n
        manifest.append({"session": r["session"], "_split": r["_split"], "_orig_index": int(r["_orig_index"]),
                         "audio_file": os.path.basename(out_path),
                         "audio_start_s": pos / sr0, "audio_end_s": (pos + len(data)) / sr0,
                         "sample_rate": sr0})
        worst = max(worst, abs(len(data) / sr0 - r["duration"]))
        chunks.append(data)
        pos += len(data)
        prev_end = r["end_time"]
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    sf.write(out_path, np.concatenate(chunks), sr0, format="FLAC", subtype="PCM_16")
    return manifest, sr0, worst


def run(repo, labeled_dir, out_dir, only):
    from datasets import Audio, load_dataset  # imported here so --selftest needs no datasets

    cache = {}

    def get_bytes(split, idx):
        if split not in cache:
            print(f"loading HF split '{split}' ...")
            cache[split] = load_dataset(repo, split=split, token=HF_TOKEN).cast_column("audio", Audio(decode=False))
        return cache[split][idx]["audio"]["bytes"]

    paths = sorted(glob.glob(os.path.join(labeled_dir, "*.csv")))
    if only:
        paths = [p for p in paths if any(f"_{s}_" in os.path.basename(p) for s in only)]
    if not paths:
        raise SystemExit("No matching labeled/*.csv files.")
    manifest, rates, worst, hours = [], set(), 0.0, 0.0
    for p in paths:
        name = os.path.basename(p).removesuffix(".csv")
        df = pd.read_csv(p, usecols=["session", "_split", "_orig_index", "start_time", "end_time", "duration"])
        m, sr, w = build_session(df, get_bytes, os.path.join(out_dir, f"{name}.flac"))
        manifest.extend(m)
        rates.add(sr)
        worst = max(worst, w)
        hours += m[-1]["audio_end_s"] / 3600
        print(f"{name}: {len(m)} rows, {m[-1]['audio_end_s'] / 60:.1f} min, {sr} Hz")
    pd.DataFrame(manifest).to_csv("audio_manifest.csv", index=False)
    print(f"\nWrote {len(manifest)} manifest rows -> audio_manifest.csv and {len(paths)} FLAC files in {out_dir}/")
    print(f"Sample rate(s): {sorted(rates)}   total audio: {hours:.2f} h")
    print(f"Largest |clip length - 'duration'| across rows: {worst * 1000:.1f} ms")
    if decode.warned_stereo:
        print("NOTE: some clips were multi-channel and were averaged to mono.")


# ---------------------------------------------------------------- self-test
def selftest():
    import tempfile
    sr = 8000

    def tone(freq, sec):
        t = np.arange(int(sec * sr)) / sr
        return (0.3 * np.sin(2 * np.pi * freq * t)).astype("float32")

    def enc(x):
        b = io.BytesIO()
        sf.write(b, x, sr, format="WAV", subtype="PCM_16")
        return b.getvalue()

    # 4 rows, given OUT of order; a 1.0 s gap (an excluded row) between orig 1 and orig 2;
    # orig 3's clip is 3 ms longer than its interval (rounding jitter).
    clips = {0: tone(300, 1.0), 1: tone(400, 2.0), 2: tone(500, 1.5), 3: tone(600, 2.003)}
    rows = pd.DataFrame({
        "session": "Hijack_S999_T0_Con123", "_split": "train", "_orig_index": [2, 0, 3, 1],
        "start_time": [4.0, 0.0, 5.5, 1.0], "end_time": [5.5, 1.0, 7.5, 3.0],
        "duration": [1.5, 1.0, 2.0, 2.0]})
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "s.flac")
        manifest, sr_out, worst = build_session(rows, lambda s, i: enc(clips[i]), out)
        assert sr_out == sr
        m = pd.DataFrame(manifest).sort_values("audio_start_s").reset_index(drop=True)
        assert list(m["_orig_index"]) == [0, 1, 2, 3], m
        # start_time order was respected; gap of 1.0 s was inserted between orig 1 and 2
        assert abs(m.loc[2, "audio_start_s"] - 4.0) < 1e-3, m
        assert abs(m.loc[1, "audio_end_s"] - 3.0) < 1e-3, m
        assert abs(worst - 0.003) < 1e-3, worst
        data, sr2 = sf.read(out, dtype="float32")
        assert sr2 == sr
        # the silent gap really is silent, and a tone window matches its source
        gap = data[int(3.1 * sr):int(3.9 * sr)]
        assert np.abs(gap).max() < 1e-4
        seg = data[int(m.loc[2, "audio_start_s"] * sr):int(m.loc[2, "audio_end_s"] * sr)]
        assert np.abs(seg - clips[2][:len(seg)]).max() < 1e-3
    print("selftest passed (ordering, gap silence, offsets, round-trip)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo")
    ap.add_argument("--labeled", default="labeled")
    ap.add_argument("--out", default="audio")
    ap.add_argument("--sessions", nargs="*")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    elif not a.repo:
        sys.exit("--repo is required (the HF dataset id you load the parquet from)")
    else:
        run(a.repo, a.labeled, a.out, a.sessions)