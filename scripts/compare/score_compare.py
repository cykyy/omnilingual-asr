"""Score many ASR systems on the RegSpeech12 test split with one script and the same rules.

Every system is scored on the same clips, against the same references, under three rules:

* strict      words split on whitespace, nothing changed (punctuation and the "<>" marker
              count). The main metric of the thesis.
* lenient     punctuation, symbols and the "<>" marker removed (Unicode P* and S*); Bangla
              vowel signs and hasanta are kept.
* banglatalk  each word passed through the Bangla Unicode normaliser (bnunicodenormalizer),
              then punctuation removed, following the BanglaTalk ablation order
              (arXiv 2510.06188: +Unicode normalisation, then +punctuation removal).
              Words the normaliser rejects are dropped.

For each system and rule: WER and CER (characters including spaces) with a 95% bootstrap
interval over clips, the paired difference from --compare-to with its interval, and WER per
region with intervals. A clip a system has no output for counts as an empty hypothesis (all
words deleted), and the number of such clips is reported.

Systems are given as NAME=PATH, where PATH is
  * a TSV with a header and an "id" (or "file_name") column; the hypothesis column is
    "hyp" unless given after "#": results/test_hyps.tsv#beam + word LM
  * a CSV, or a glob of CSVs, with "file_name" and "hypothesis" columns (thesis zero-shot
    outputs); repeated rows keep the last one.
IDs are file names without extension (test_sylhet_0001).

    python scripts/compare/score_compare.py \
        --refs lm_work/rescore/test_hyps.tsv \
        --system "ours (rescoring)=lm_work/rescore/test_hyps.tsv#n-gram + neural LM rescoring" \
        --system "BRDialect + 5-gram=compare/brdialect.tsv#lm" \
        --compare-to "ours (rescoring)" --out-dir compare/scores
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lm"))
import numpy as np  # noqa: E402

from lm_metrics import edit_distance, no_punct, strict  # noqa: E402

RULES = ("strict", "lenient", "banglatalk")


@lru_cache(maxsize=None)
def _bn_normalizer():
    from bnunicodenormalizer import Normalizer

    return Normalizer()


@lru_cache(maxsize=200_000)
def _bn_word(word: str) -> str:
    out = _bn_normalizer()(word)["normalized"]
    return out or ""


def apply_rule(text: str, rule: str) -> str:
    if rule == "strict":
        return strict(text)
    if rule == "lenient":
        return no_punct(text)
    return no_punct(" ".join(_bn_word(w) for w in strict(text).split()))


def stem(name: str) -> str:
    return Path(name).stem


def load_system(spec: str) -> dict[str, str]:
    path, _, column = spec.partition("#")
    if path.endswith(".csv") or any(ch in path for ch in "*?["):
        files = sorted(glob.glob(path))
        if not files:
            raise SystemExit(f"No files match {path}")
        out = {}
        for f in files:
            with open(f, encoding="utf-8-sig", newline="") as fh:
                for row in csv.DictReader(fh):
                    out[stem(row["file_name"])] = row[column or "hypothesis"] or ""
        return out
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))
    id_col = "id" if "id" in rows[0] else "file_name"
    col = column or "hyp"
    if col not in rows[0]:
        raise SystemExit(f"{path}: no column '{col}'; columns are {list(rows[0])}")
    return {stem(r[id_col]): r[col] or "" for r in rows}


def clip_counts(ref: str, hyp: str, rule: str) -> dict[str, int]:
    r, h = apply_rule(ref, rule), apply_rule(hyp, rule)
    return {"we": edit_distance(r.split(), h.split()), "wn": len(r.split()),
            "ce": edit_distance(list(r), list(h)), "cn": len(r)}


def rate(rows, idx, e, n) -> float:
    tot_n = sum(rows[i][n] for i in idx)
    return 100.0 * sum(rows[i][e] for i in idx) / tot_n if tot_n else float("nan")


_DRAWS: dict = {}


def draws(idx: tuple, resamples: int, seed: int) -> np.ndarray:
    """Resampled clip indices, shared by every system (so differences are paired)."""
    key = (idx, resamples, seed)
    if key not in _DRAWS:
        rng = np.random.default_rng([seed, len(idx)])
        _DRAWS[key] = np.asarray(idx)[rng.integers(0, len(idx), size=(resamples, len(idx)))]
    return _DRAWS[key]


def bootstrap(rows, idx, e, n, resamples, seed, base=None):
    """95% interval of the rate (or of rate - base rate, paired) over resampled clips."""
    d = draws(tuple(idx), resamples, seed)
    err = np.array([r[e] for r in rows], dtype=np.float64)
    tot = np.array([r[n] for r in rows], dtype=np.float64)
    vals = 100.0 * err[d].sum(1) / tot[d].sum(1)
    if base is not None:
        b_err = np.array([r[e] for r in base], dtype=np.float64)
        vals = vals - 100.0 * b_err[d].sum(1) / tot[d].sum(1)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--refs", required=True, help="TSV with id, region, ref columns (e.g. rescore/test_hyps.tsv)")
    p.add_argument("--system", action="append", required=True, help="NAME=PATH[#column]; repeat")
    p.add_argument("--compare-to", default=None, help="system NAME that differences are measured against")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--resamples", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    with open(args.refs, encoding="utf-8", newline="") as fh:
        ref_rows = list(csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))
    ids = [r["id"] for r in ref_rows]
    refs = {r["id"]: r["ref"] for r in ref_rows}
    regions = {r["id"]: r["region"] for r in ref_rows}
    systems = {}
    for spec in args.system:
        name, _, path = spec.partition("=")
        if not path:
            raise SystemExit(f"--system needs NAME=PATH, got {spec}")
        systems[name] = load_system(path)
    if args.compare_to and args.compare_to not in systems:
        raise SystemExit(f"--compare-to {args.compare_to!r} is not one of the systems")

    idx = list(range(len(ids)))
    by_region = {}
    for i, cid in enumerate(ids):
        by_region.setdefault(regions[cid], []).append(i)
    counts = {name: {rule: [clip_counts(refs[c], hyps.get(c, ""), rule) for c in ids] for rule in RULES}
              for name, hyps in systems.items()}
    results = {}
    for name, hyps in systems.items():
        missing = sum(c not in hyps for c in ids)
        res = {"missing_clips": missing}
        for rule in RULES:
            rows = counts[name][rule]
            d = {"wer": rate(rows, idx, "we", "wn"), "cer": rate(rows, idx, "ce", "cn")}
            d["wer_ci"] = bootstrap(rows, idx, "we", "wn", args.resamples, args.seed)
            d["cer_ci"] = bootstrap(rows, idx, "ce", "cn", args.resamples, args.seed)
            if args.compare_to and name != args.compare_to:
                base = counts[args.compare_to][rule]
                d["wer_diff"] = d["wer"] - rate(base, idx, "we", "wn")
                d["wer_diff_ci"] = bootstrap(rows, idx, "we", "wn", args.resamples, args.seed, base)
            d["per_region"] = {reg: {"clips": len(ri), "wer": rate(rows, ri, "we", "wn"),
                                     "wer_ci": bootstrap(rows, ri, "we", "wn", args.resamples, args.seed)}
                               for reg, ri in sorted(by_region.items())}
            res[rule] = d
        results[name] = res
        print(f"scored {name}: strict WER {res['strict']['wer']:.2f}%"
              + (f" ({missing} clips without output)" if missing else ""))

    f = lambda v: f"{v:.2f}"
    ci = lambda c: f"[{c[0]:.2f}, {c[1]:.2f}]"
    lines = [f"Test clips: {len(ids)}. 95% bootstrap intervals over clips ({args.resamples} resamples).", ""]
    lines.append("| System | " + " | ".join(f"WER {r} | CER {r}" for r in RULES) + " |")
    lines.append("|---|" + "---:|---:|" * len(RULES))
    for name, res in results.items():
        cells = []
        for rule in RULES:
            d = res[rule]
            cells += [f"{f(d['wer'])} {ci(d['wer_ci'])}", f"{f(d['cer'])} {ci(d['cer_ci'])}"]
        note = f" ({res['missing_clips']} clips missing)" if res["missing_clips"] else ""
        lines.append(f"| {name}{note} | " + " | ".join(cells) + " |")
    if args.compare_to:
        lines += ["", f"WER difference from {args.compare_to} (points; positive = worse than it), paired bootstrap:",
                  "", "| System | " + " | ".join(RULES) + " |", "|---|" + "---:|" * len(RULES)]
        for name, res in results.items():
            if name == args.compare_to:
                continue
            lines.append(f"| {name} | " + " | ".join(
                f"{res[r]['wer_diff']:+.2f} {ci(res[r]['wer_diff_ci'])}" for r in RULES) + " |")
    regs = sorted(by_region)
    for rule in ("strict", "lenient"):
        lines += ["", f"WER per region ({rule}), with 95% intervals:", "",
                  "| System | " + " | ".join(f"{r} ({len(by_region[r])})" for r in regs) + " |",
                  "|---|" + "---:|" * len(regs)]
        for name, res in results.items():
            pr = res[rule]["per_region"]
            lines.append(f"| {name} | " + " | ".join(
                f"{pr[r]['wer']:.1f} [{pr[r]['wer_ci'][0]:.1f}, {pr[r]['wer_ci'][1]:.1f}]" for r in regs) + " |")
    text = "\n".join(lines)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "comparison.md").write_text(text + "\n", encoding="utf-8")
    (args.out_dir / "comparison.json").write_text(json.dumps(
        {"rules": RULES, "test_clips": len(ids), "compare_to": args.compare_to, "results": results},
        indent=1, ensure_ascii=False), encoding="utf-8")
    print("\n" + text + f"\n\nWrote {args.out_dir}/comparison.md and comparison.json")


if __name__ == "__main__":
    main()
