# findSpeakerTypos.py
"""Diagnostic: show every row whose speaker_id credits a speaker who is
nearly absent from its session (<= --max-rows rows), with the rows before and
after, so a typo ('M4' for 'M04') can be told from a real rare speaker.
Reads labeled/*.csv. Changes nothing.

Usage: python findSpeakerTypos.py [labeled_dir] [--max-rows 2]
"""
import argparse
import glob
import os
import re
from collections import Counter

import pandas as pd


def speakers(x):
    return frozenset(s for s in re.split(r"[&฿%]", str(x)) if s)


def main(d, max_rows):
    for p in sorted(glob.glob(os.path.join(d, "*.csv"))):
        df = pd.read_csv(p).sort_values("start_time", kind="stable").reset_index(drop=True)
        sets = [speakers(s) for s in df["speaker_id"]]
        cnt = Counter(sp for s in sets for sp in s)
        if len(cnt) == 3:
            continue
        rare = {sp for sp, k in cnt.items() if k <= max_rows}
        name = os.path.basename(p).removesuffix(".csv")
        print(f"\n== {name}  speakers: {dict(cnt.most_common())}")
        for i, s in enumerate(sets):
            if s & rare:
                for j in range(max(i - 1, 0), min(i + 2, len(df))):
                    mark = ">>" if j == i else "  "
                    print(f" {mark} row {j} {df['start_time'][j]:8.2f}s {df['speaker_id'][j]!s:14} {str(df['sentence'][j])[:50]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("labeled_dir", nargs="?", default="labeled")
    ap.add_argument("--max-rows", type=int, default=2)
    a = ap.parse_args()
    main(a.labeled_dir, a.max_rows)