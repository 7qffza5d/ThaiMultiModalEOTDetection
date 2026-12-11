# assembleDataset.py
"""Step 4b of dataset assembling: join labeled/*.csv with audio_manifest.csv and
write one table per split (dataset/train|validation|test.parquet, + .csv).

Each output row is one labeled utterance. Rows without a label (overlap_other,
overlap_edge, last_row; see buildTurnsAndLabels.py) are dropped by default;
--keep-unlabeled keeps them with an empty y.

Audio is NOT copied into the tables. Each row carries a reference to its
session FLAC and the window to read:
  audio_file, sample_rate
  audio_start_s, audio_end_s    the utterance itself
  ctx_start_s                   start of the window including --context-s seconds
                                of preceding audio (clamped at 0). With the default
                                --context-s 0 the window is just the utterance.
Read a window with load_window(row, audio_dir) below: frames
[ctx_start_s*sr, audio_end_s*sr) of the session file. The window ENDS at the
end of the utterance, which is when an EOT decision has to be made.

'split' is the assigned (speaker-disjoint) split; '_split' stays as published.

Usage:
  python assembleDataset.py [--labeled labeled] [--manifest audio_manifest.csv]
                            [--audio audio] [--out dataset] [--context-s 0]
                            [--keep-unlabeled] [--check 5]
  python assembleDataset.py --selftest
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import soundfile as sf

SPLITS = ("train", "validation", "test")
KEEP = ["session", "split", "_split", "_orig_index", "speaker_id", "speaker_set", "floor_holder",
        "is_overlap", "overlap_pattern", "turn_id", "sentence", "y", "y_excluded_reason",
        "start_time", "end_time", "duration", "n_words", "tag_density", "n_noise_tags",
        "n_unk_tags", "n_r_tags", "unk_leading", "unk_trailing", "has_leading_pad",
        "has_trailing_pad", "speaker_id_fixed"]


def load_window(row, audio_dir):
    """Return (samples float32 mono, sample_rate) for a table row's audio window."""
    sr = int(row["sample_rate"])
    start = int(round(row["ctx_start_s"] * sr))
    stop = int(round(row["audio_end_s"] * sr))
    data, sr_file = sf.read(os.path.join(audio_dir, row["audio_file"]), start=start, stop=stop,
                            dtype="float32")
    assert sr_file == sr, (sr_file, sr)
    return data, sr


def assemble(labeled_dir, manifest_path, context_s, keep_unlabeled):
    paths = sorted(glob.glob(os.path.join(labeled_dir, "*.csv")))
    if not paths:
        raise SystemExit(f"No CSV files found in {labeled_dir}/")
    rows = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    man = pd.read_csv(manifest_path)
    n0 = len(rows)
    rows = rows.merge(man, on=["session", "_split", "_orig_index"], how="left", validate="one_to_one")
    missing = rows["audio_file"].isna().sum()
    if missing:
        raise SystemExit(f"{missing} of {n0} rows have no audio in the manifest "
                         f"(e.g. {rows.loc[rows['audio_file'].isna(), 'session'].iloc[0]}); "
                         f"re-run buildSessionAudio.py")
    rows["ctx_start_s"] = (rows["audio_start_s"] - context_s).clip(lower=0.0)
    if not keep_unlabeled:
        rows = rows[rows["y"].notna()]
    rows = rows.copy()
    rows["y"] = rows["y"].astype("Int64")
    cols = [c for c in KEEP if c in rows.columns] + [
        "audio_file", "sample_rate", "audio_start_s", "audio_end_s", "ctx_start_s"]
    return rows[cols].sort_values(["session", "start_time"], kind="stable").reset_index(drop=True)


def write(rows, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    parquet_ok = True
    for split in SPLITS:
        part = rows[rows["split"] == split].reset_index(drop=True)
        part.to_csv(os.path.join(out_dir, f"{split}.csv"), index=False, encoding="utf-8")
        if parquet_ok:
            try:
                part.to_parquet(os.path.join(out_dir, f"{split}.parquet"), index=False)
            except Exception as e:
                parquet_ok = False
                print(f"(parquet skipped: {type(e).__name__}: {e}) - CSVs are complete.")
        lab = part[part["y"].notna()]
        print(f"{split:11} sessions {part['session'].nunique():3}  rows {len(part):6}  "
              f"labeled {len(lab):6}  y=1 {lab['y'].mean():.3f}  hours {(part['end_time'] - part['start_time']).sum() / 3600:.2f}")
    return parquet_ok


def check(rows, audio_dir, n):
    """Read n random windows per split; confirm each has the expected length."""
    rng = np.random.default_rng(0)
    bad = 0
    for split in SPLITS:
        part = rows[rows["split"] == split]
        for _, r in part.iloc[rng.permutation(len(part))[:n]].iterrows():
            data, sr = load_window(r, audio_dir)
            want = r["audio_end_s"] - r["ctx_start_s"]
            if abs(len(data) / sr - want) > 0.002:
                bad += 1
                print(f"  MISMATCH {r['session']} idx {r['_orig_index']}: {len(data) / sr:.3f}s vs {want:.3f}s")
    print(f"window check: {'all ok' if not bad else f'{bad} mismatches'} ({n} per split)")


def selftest():
    import tempfile
    sr = 8000
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(f"{d}/labeled"); os.makedirs(f"{d}/audio")
        wav = (0.2 * np.sin(2 * np.pi * 300 * np.arange(sr * 6) / sr)).astype("float32")
        sf.write(f"{d}/audio/S1.flac", wav, sr)
        lab = pd.DataFrame({
            "session": "S1", "_split": "train", "split": "test", "_orig_index": [0, 1, 2],
            "speaker_id": "A", "sentence": list("abc"), "y": [0, 1, np.nan],
            "start_time": [0.0, 2.0, 4.0], "end_time": [2.0, 4.0, 6.0], "duration": 2.0})
        lab.to_csv(f"{d}/labeled/S1.csv", index=False)
        pd.DataFrame({"session": "S1", "_split": "train", "_orig_index": [0, 1, 2],
                      "audio_file": "S1.flac", "audio_start_s": [0.0, 2.0, 4.0],
                      "audio_end_s": [2.0, 4.0, 6.0], "sample_rate": sr}).to_csv(f"{d}/m.csv", index=False)
        rows = assemble(f"{d}/labeled", f"{d}/m.csv", context_s=1.5, keep_unlabeled=False)
        assert len(rows) == 2 and list(rows["y"]) == [0, 1], rows
        assert list(rows["split"]) == ["test", "test"]            # assigned split, not _split
        assert list(rows["ctx_start_s"]) == [0.0, 0.5], list(rows["ctx_start_s"])   # clamped at 0
        data, got_sr = load_window(rows.iloc[1], f"{d}/audio")
        assert got_sr == sr and len(data) == int(3.5 * sr), len(data)   # 0.5s..4.0s
        assert len(assemble(f"{d}/labeled", f"{d}/m.csv", 0, True)) == 3
        # a row missing from the manifest must be a hard error
        pd.read_csv(f"{d}/m.csv").iloc[:2].to_csv(f"{d}/m2.csv", index=False)
        try:
            assemble(f"{d}/labeled", f"{d}/m2.csv", 0, False)
            raise AssertionError("expected SystemExit")
        except SystemExit:
            pass
    print("selftest passed (join, split column, context clamp, window read, missing-audio error)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--labeled", default="labeled")
    ap.add_argument("--manifest", default="audio_manifest.csv")
    ap.add_argument("--audio", default="audio")
    ap.add_argument("--out", default="dataset")
    ap.add_argument("--context-s", type=float, default=0.0)
    ap.add_argument("--keep-unlabeled", action="store_true")
    ap.add_argument("--check", type=int, default=5, help="random windows per split to read back (0 = skip)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    else:
        table = assemble(a.labeled, a.manifest, a.context_s, a.keep_unlabeled)
        write(table, a.out)
        print(f"\nWrote {len(table)} rows to {a.out}/  (context window: {a.context_s}s)")
        if a.check:
            check(table, a.audio, a.check)