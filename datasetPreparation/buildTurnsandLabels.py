# buildTurnsAndLabels.py
"""Step 3: turn and EOT-label construction on top of the verified alignment
(section 4.1 of the reference doc), using the floor-holder overlap rule.

Reads timestamped/*.csv (one file per session, written by
alignTextGridsToParquet.py), writes labeled/<session>.csv (+ .parquet when
pyarrow can write it), and prints class balance and exclusion counts.

Rule, per session (a session file is one conversation; rows are in time order):

  Single-speaker row            floor holder = that speaker.
  Overlap run                   a maximal stretch of consecutive rows whose
                                speaker_id credits 2+ speakers. The rows just
                                before and after a run are single-speaker.
    resume / handoff /          the run is attributed to the speaker who held
    third_party                 the floor BEFORE it (floor holder = before).
    other / edge                excluded: no floor holder, no label.
  Turn                          maximal run of consecutive rows with the same
                                floor holder. An excluded stretch breaks turns.
  Label y for row i             1 if the floor holder of row i+1 differs from
                                row i's, else 0.  Consequences:
                                  - rows inside a run are y=0, except the last
                                    row of a handoff / third_party run (y=1);
                                  - the row before an excluded run is y=1 if its
                                    speaker is NOT among the run's speakers
                                    (they stopped talking), else y=0;
                                  - the last row of a session has no next row
                                    and is excluded (y empty).
  Tags                          <unk> etc. are NOT used for filtering; the
                                n_unk_tags / unk_* columns pass through as flags.

Pattern definitions (before = speaker of the row before the run, after = the
row after, S = union of speakers in the run):
  resume       before == after and before in S      A -> A&B -> A
  handoff      before != after, both in S           A -> A&B -> B
  third_party  before in S, after not in S          A -> A&B -> C
  other        before not in S (or missing)         A -> B&C -> ...
  edge         the run touches the start/end of the session
classify() mirrors analyze_overlap_context.py; keep the two in sync.

Usage:
  python buildTurnsAndLabels.py [timestamped_dir] [--out-dir labeled]
  python buildTurnsAndLabels.py --selftest
"""
import argparse
import glob
import os
import re

import pandas as pd


def speakers(speaker_id):
    # Same normalization as get_speakers(): '&' delimits, '฿' and '%' are typos for it.
    return frozenset(s for s in re.split(r"[&฿%]", str(speaker_id)) if s)


def single(speaker_set):
    return next(iter(speaker_set)) if len(speaker_set) == 1 else None


def classify(before, after, union, at_edge):
    if at_edge:
        return "edge"
    if before is None or after is None:
        return "other"
    if before == after:
        return "resume" if before in union else "other"
    if before in union and after in union:
        return "handoff"
    if before in union:
        return "third_party"
    return "other"


INCLUDED_PATTERNS = ("resume", "handoff", "third_party")


def label_session(df):
    """Return a copy of one session's rows with floor-holder, turn and label columns."""
    df = df.sort_values("start_time", kind="stable").reset_index(drop=True)
    sets = [speakers(s) for s in df["speaker_id"]]
    n = len(df)

    holder = [None] * n
    run_id = [-1] * n
    pattern = [""] * n
    reason = [""] * n
    union_after_row = {}  # index of the row BEFORE a run -> union of that run's speakers

    run_counter, i = 0, 0
    while i < n:
        if len(sets[i]) == 1:
            holder[i] = next(iter(sets[i]))
            i += 1
            continue
        if len(sets[i]) == 0:
            reason[i] = "no_speaker"
            i += 1
            continue
        j = i
        while j + 1 < n and len(sets[j + 1]) > 1:
            j += 1
        at_edge = (i == 0) or (j + 1 >= n)
        before = single(sets[i - 1]) if i > 0 else None
        after = single(sets[j + 1]) if j + 1 < n else None
        union = frozenset().union(*sets[i:j + 1])
        pat = classify(before, after, union, at_edge)
        for k in range(i, j + 1):
            run_id[k], pattern[k] = run_counter, pat
            if pat in INCLUDED_PATTERNS:
                holder[k] = before
            else:
                reason[k] = f"overlap_{pat}"
        if i > 0:
            union_after_row[i - 1] = union
        run_counter += 1
        i = j + 1

    y = [None] * n
    for i in range(n - 1):
        if holder[i] is None:
            continue
        if holder[i + 1] is not None:
            y[i] = int(holder[i] != holder[i + 1])
        elif i in union_after_row:  # next row starts an excluded run
            y[i] = 0 if holder[i] in union_after_row[i] else 1
    for i in range(n):
        if y[i] is None and not reason[i]:
            reason[i] = "last_row" if i == n - 1 else "no_next_label"

    turn_id, turn, prev = [None] * n, -1, None
    for i in range(n):
        if holder[i] is None:
            prev = None
            continue
        if holder[i] != prev:
            turn += 1
        turn_id[i], prev = turn, holder[i]

    out = df.copy()
    out["speaker_set"] = ["&".join(sorted(s)) for s in sets]
    out["is_overlap"] = [len(s) > 1 for s in sets]
    out["overlap_run_id"] = run_id
    out["overlap_pattern"] = pattern
    out["floor_holder"] = holder
    out["turn_id"] = pd.array(turn_id, dtype="Int64")
    out["y"] = pd.array(y, dtype="Int64")
    out["y_excluded_reason"] = reason
    return out


def summarize(rows):
    total = len(rows)
    lab = rows[rows["y"].notna()]
    y1, y0 = int((lab["y"] == 1).sum()), int((lab["y"] == 0).sum())
    print(f"\nSessions: {rows['session'].nunique()}   rows: {total}")
    print(f"Labeled rows: {len(lab)} ({len(lab) / total:.1%})   y=1 (EOT): {y1} ({y1 / len(lab):.1%})   "
          f"y=0: {y0} ({y0 / len(lab):.1%})   ratio y=0:y=1 = {y0 / max(y1, 1):.2f}:1")

    print("\nRows without a label, by reason:")
    print(rows[rows["y"].isna()]["y_excluded_reason"].value_counts().to_string())

    print("\nLabeled rows by kind (EOT rate):")
    by_kind = lab.groupby("is_overlap")["y"].agg(["count", "mean"])
    by_kind.index = ["single-speaker" if not k else "overlap-run" for k in by_kind.index]
    print(by_kind.rename(columns={"count": "rows", "mean": "y=1 rate"}).to_string(float_format=lambda v: f"{v:.3f}"))

    print("\nOverlap-run rows by pattern (all rows / labeled / y=1):")
    ov = rows[rows["is_overlap"]]
    for pat, g in ov.groupby("overlap_pattern"):
        gl = g[g["y"].notna()]
        print(f"  {pat:12} {len(g):6} / {len(gl):6} / {int((gl['y'] == 1).sum()):6}")

    turns = rows.dropna(subset=["turn_id"]).groupby(["session", "turn_id"]).size()
    print(f"\nTurns: {len(turns)}   rows per turn: median {turns.median():.0f}, "
          f"mean {turns.mean():.2f}, p90 {turns.quantile(.9):.0f}, max {turns.max()}")

    if "_split" in rows.columns:
        print("\nBy split (labeled rows, EOT rate):")
        print(lab.groupby("_split")["y"].agg(["count", "mean"]).rename(
            columns={"count": "rows", "mean": "y=1 rate"}).to_string(float_format=lambda v: f"{v:.3f}"))
        straddle = (rows.groupby("session")["_split"].nunique() > 1).sum()
        print(f"Sessions whose rows span more than one split (should be 0): {straddle}")


def run(timestamped_dir, out_dir):
    paths = sorted(glob.glob(os.path.join(timestamped_dir, "*.csv")))
    if not paths:
        raise SystemExit(f"No CSV files found in {timestamped_dir}/")
    os.makedirs(out_dir, exist_ok=True)
    frames, parquet_ok = [], True
    for p in paths:
        session = os.path.basename(p).removesuffix(".csv")
        df = label_session(pd.read_csv(p))
        df.insert(0, "session", session)
        df.to_csv(os.path.join(out_dir, f"{session}.csv"), index=False, encoding="utf-8")
        if parquet_ok:
            try:
                df.to_parquet(os.path.join(out_dir, f"{session}.parquet"), index=False)
            except Exception as e:  # e.g. pyarrow missing or blocked by policy
                parquet_ok = False
                print(f"(parquet output skipped: {type(e).__name__}: {e}) - CSVs are complete.")
        frames.append(df)
    print(f"Wrote {len(frames)} labeled sessions to {out_dir}/")
    summarize(pd.concat(frames, ignore_index=True))


# ---------------------------------------------------------------- self-test
def _seq_df(spk):
    return pd.DataFrame({"speaker_id": spk, "sentence": [f"t{i}" for i in range(len(spk))],
                         "start_time": [float(i) for i in range(len(spk))],
                         "end_time": [float(i) + 1 for i in range(len(spk))]})


def _col(df, name):
    return [None if pd.isna(v) else (int(v) if name in ("y", "turn_id") else v) for v in df[name]]


def selftest():
    # T1 exercises every pattern, a multi-row run, the 'before an excluded run' rule,
    # an edge run at the end, and the '฿'/'%' delimiter typos.
    t1 = ["A", "A&B", "A", "A฿B", "B", "B%C", "A", "B&C", "C&D", "C", "A&C", "C", "B", "A&B"]
    #      0     1     2     3      4     5      6     7      8      9    10     11   12   13
    r = label_session(_seq_df(t1))
    assert _col(r, "overlap_pattern") == ["", "resume", "", "handoff", "", "third_party", "",
                                          "other", "other", "", "resume", "", "", "edge"], _col(r, "overlap_pattern")
    assert _col(r, "floor_holder") == ["A", "A", "A", "A", "B", "B", "A", None, None, "C", "C", "C", "B", None]
    assert _col(r, "y") == [0, 0, 0, 1, 0, 1, 1, None, None, 0, 0, 1, 0, None], _col(r, "y")
    assert _col(r, "turn_id") == [0, 0, 0, 0, 1, 1, 2, None, None, 3, 3, 3, 4, None], _col(r, "turn_id")
    assert _col(r, "y_excluded_reason")[7] == "overlap_other" and _col(r, "y_excluded_reason")[13] == "overlap_edge"
    # T2: a run at the session start is excluded; the last row has no label.
    r = label_session(_seq_df(["A&B", "B&A", "B", "B", "A"]))
    assert _col(r, "y") == [None, None, 0, 1, None], _col(r, "y")
    assert _col(r, "turn_id") == [None, None, 0, 0, 1]
    assert _col(r, "y_excluded_reason") == ["overlap_edge", "overlap_edge", "", "", "last_row"]
    # T3: a multi-row handoff run: interior rows y=0, last row of the run y=1.
    r = label_session(_seq_df(["A", "A&B", "B&A", "A&B", "B"]))
    assert _col(r, "overlap_pattern")[1:4] == ["handoff"] * 3
    assert _col(r, "y") == [0, 0, 0, 1, None], _col(r, "y")
    # T4: rows given out of time order are sorted first.
    d = _seq_df(["A", "B", "A"]).iloc[[2, 0, 1]]
    assert _col(label_session(d), "y") == [1, 1, None]
    print("selftest passed (4 cases, all patterns and edge rules)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("timestamped_dir", nargs="?", default="timestamped")
    ap.add_argument("--out-dir", default="labeled")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    selftest() if a.selftest else run(a.timestamped_dir, a.out_dir)