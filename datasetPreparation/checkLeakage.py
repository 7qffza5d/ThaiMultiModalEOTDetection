# checkSplitLeakage.py
"""Speaker / speaker-trio leakage check across train/validation/test (section 3
of the reference doc: "confirm no speaker ID, and ideally no exact speaker
trio, crosses splits"). Diagnostic only: changes nothing.

Reads labeled/*.csv (needs columns session, speaker_id, _split) and reports:
  1. per split: sessions, distinct speakers, rows;
  2. speakers present in more than one split, and the share of validation/test
     rows that include a speaker who also appears in train;
  3. exact speaker trios (a session's full speaker set) present in more than
     one split;
  4. session groups linked by shared speakers (connected components). Linking
     transitively is right for this check, unlike for conversation
     reconstruction (see the doc): if one participant bridges two sessions,
     both belong to the same leakage group. If every group lies inside one
     split there is no leakage; if a big group spans splits, a clean re-split
     by group would have to move or drop whole groups.
Writes speaker_split_leakage.csv (one row per speaker).

Usage:
  python checkSplitLeakage.py [labeled_dir]
  python checkSplitLeakage.py --selftest
"""
import argparse
import glob
import os
import re
from collections import Counter, defaultdict

import pandas as pd

SPLITS = ("train", "validation", "test")


def speakers(speaker_id):
    return frozenset(s for s in re.split(r"[&฿%]", str(speaker_id)) if s)


def analyze(sessions):
    """sessions: {name: {"split": str, "row_sets": [frozenset, ...]}}"""
    for s in sessions.values():
        s["speakers"] = frozenset().union(*s["row_sets"])

    spk_sessions = defaultdict(lambda: defaultdict(set))   # speaker -> split -> sessions
    for name, s in sessions.items():
        for sp in s["speakers"]:
            spk_sessions[sp][s["split"]].add(name)
    shared = {sp: set(by) for sp, by in spk_sessions.items() if len(by) > 1}

    train_speakers = {sp for sp, by in spk_sessions.items() if "train" in by}
    exposure = {}
    for split in SPLITS:
        if split == "train":
            continue
        rows = [rs for s in sessions.values() if s["split"] == split for rs in s["row_sets"]]
        hit = sum(1 for rs in rows if rs & train_speakers)
        exposure[split] = (hit, len(rows))

    trio_splits = defaultdict(set)
    for s in sessions.values():
        trio_splits[s["speakers"]].add(s["split"])
    trio_leaks = {t: sp for t, sp in trio_splits.items() if len(sp) > 1}

    parent = {n: n for n in sessions}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for sp, by in spk_sessions.items():
        names = [n for ns in by.values() for n in ns]
        for n in names[1:]:
            parent[find(n)] = find(names[0])
    groups = defaultdict(list)
    for n in sessions:
        groups[find(n)].append(n)
    components = [(sorted(ns), {sessions[n]["split"] for n in ns}) for ns in groups.values()]
    return {"spk_sessions": spk_sessions, "shared": shared, "exposure": exposure,
            "trio_leaks": trio_leaks, "components": components}


def load(labeled_dir):
    sessions = {}
    for p in sorted(glob.glob(os.path.join(labeled_dir, "*.csv"))):
        df = pd.read_csv(p, usecols=lambda c: c in ("session", "speaker_id", "split", "_split"))
        split_col = "split" if "split" in df.columns else "_split"  # 'split' = assigned, '_split' = as published
        splits = df[split_col].unique()
        name = os.path.basename(p).removesuffix(".csv")
        if len(splits) != 1:
            print(f"WARNING: {name} spans splits {list(splits)}; using the first")
        sessions[name] = {"split": splits[0], "row_sets": [speakers(s) for s in df["speaker_id"]]}
    if not sessions:
        raise SystemExit(f"No CSV files found in {labeled_dir}/")
    return sessions


def report(sessions, r, out_csv="speaker_split_leakage.csv"):
    print(f"Sessions: {len(sessions)}   rows: {sum(len(s['row_sets']) for s in sessions.values())}")
    print("\nPer split:")
    for split in SPLITS:
        ss = [s for s in sessions.values() if s["split"] == split]
        spk = frozenset().union(*[s["speakers"] for s in ss]) if ss else frozenset()
        print(f"  {split:11} sessions {len(ss):3}   distinct speakers {len(spk):3}   "
              f"rows {sum(len(s['row_sets']) for s in ss)}")
    sizes = Counter(len(s["speakers"]) for s in sessions.values())
    print(f"\nSpeakers per session: {dict(sorted(sizes.items()))}  (3 expected; others may be ID typos)")
    odd = {n: s for n, s in sessions.items() if len(s["speakers"]) != 3}
    if odd:
        print("\nSessions without exactly 3 speakers (rows crediting each speaker):")
        for n, s in sorted(odd.items()):
            c = Counter(sp for rs in s["row_sets"] for sp in rs)
            print(f"  {n.split('_')[1]} [{s['split']}]: " + ", ".join(f"{sp}={k}" for sp, k in c.most_common()))

    n_spk = len(r["spk_sessions"])
    print(f"\nSpeakers in more than one split: {len(r['shared'])} of {n_spk} ({len(r['shared']) / n_spk:.0%})")
    for split, (hit, tot) in r["exposure"].items():
        print(f"  {split:11} rows with a speaker who is also in train: {hit} / {tot} ({hit / max(tot, 1):.0%})")

    print(f"\nExact speaker trios present in more than one split: {len(r['trio_leaks'])}")
    for trio, sp in list(r["trio_leaks"].items())[:5]:
        print(f"  {'&'.join(sorted(trio))}: {sorted(sp)}")

    comps = sorted(r["components"], key=lambda c: -len(c[0]))
    spanning = [c for c in comps if len(c[1]) > 1]
    clean = [c for c in comps if len(c[1]) == 1]
    print(f"\nSession groups linked by shared speakers: {len(comps)}")
    print(f"  groups inside a single split: {len(clean)} ({sum(len(c[0]) for c in clean)} sessions)")
    print(f"  groups spanning 2+ splits:    {len(spanning)} ({sum(len(c[0]) for c in spanning)} sessions)")
    print(f"  largest group: {len(comps[0][0])} sessions, splits {sorted(comps[0][1])}")
    print(f"  group sizes (top 8): {[len(c[0]) for c in comps[:8]]}")
    
    print("\nGroups spanning 2+ splits:")
    for names, splits in spanning:
        n_by = Counter(sessions[n]["split"] for n in names)
        rows_by = Counter()
        for n in names:
            rows_by[sessions[n]["split"]] += len(sessions[n]["row_sets"])
        bridge = sorted(sp for sp in r["shared"]
                        if any(n in names for sps in r["spk_sessions"][sp].values() for n in sps))
        tags = ", ".join(f"{n.split('_')[1]}[{sessions[n]['split'][:2]}]" for n in names)
        print(f"  {len(names)} sessions; per split {dict(n_by)}; rows per split {dict(rows_by)}")
        print(f"    shared speakers: {', '.join(bridge)}")
        print(f"    sessions: {tags}")

    rows = []
    for sp, by in sorted(r["spk_sessions"].items()):
        rows.append({"speaker": sp, "n_splits": len(by),
                     "splits": "&".join(s for s in SPLITS if s in by),
                     **{f"sessions_{s}": len(by.get(s, ())) for s in SPLITS}})
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8")
    print(f"\nWrote {out_csv}")


def selftest():
    fs = frozenset
    sessions = {
        "S1": {"split": "train", "row_sets": [fs("AB"), fs("C")]},
        "S2": {"split": "test", "row_sets": [fs("A"), fs("D"), fs("E")]},
        "S3": {"split": "validation", "row_sets": [fs("F"), fs("GH")]},
        "S4": {"split": "train", "row_sets": [fs("F"), fs("I"), fs("J")]},
        "S5": {"split": "test", "row_sets": [fs("F"), fs("G"), fs("H")]},
        "S6": {"split": "train", "row_sets": [fs("X"), fs("Y"), fs("Z")]},
    }
    r = analyze(sessions)
    assert r["shared"] == {"A": {"train", "test"}, "F": {"train", "validation", "test"},
                           "G": {"validation", "test"}, "H": {"validation", "test"}}, r["shared"]
    assert r["trio_leaks"] == {fs("FGH"): {"validation", "test"}}
    assert r["exposure"] == {"validation": (1, 2), "test": (2, 6)}, r["exposure"]
    comps = {tuple(c[0]): c[1] for c in r["components"]}
    assert comps == {("S1", "S2"): {"train", "test"}, ("S3", "S4", "S5"): {"train", "validation", "test"},
                     ("S6",): {"train"}}, comps
    print("selftest passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("labeled_dir", nargs="?", default="labeled")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    else:
        sess = load(a.labeled_dir)
        report(sess, analyze(sess))