"""Step 6 (CPU): vocabulary analysis across all systems.

Answers the question behind word-LM vs token-LM vs LLM: how do the systems
handle words that never appear in the training transcripts (out-of-vocabulary,
OOV)? A word n-gram knows nothing about such a word: it only gives it a fixed
penalty (--unk-score-offset), so it tends to replace it with a known word.
Dialects with no standard spelling have many of them.

Reads one or more test_hyps.tsv files (from decode_lm.py, rescore_nbest.py,
llm_correct.py). Each must have id, region and ref columns; every other text
column is treated as a system (status / served_by columns are skipped).

For each system it reports:
* accuracy of reference words that are in the training vocabulary vs OOV
  (from the word alignment);
* how many output words are OOV, and how many of those are correct;
* the same per region, with the reference OOV rate.

    python scripts/lm/analyze.py \
        --train-text dataset/regspeech12/data_manifest/train.wrd \
        --hyps lm_work/results/test_hyps.tsv lm_work/rescore/test_hyps.tsv lm_work/llm/test_hyps.tsv \
        --out lm_work/analysis.txt
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lm_metrics import align, strict  # noqa: E402

SKIP = {"id", "region", "ref", "status", "served_by"}


def load(paths: list[Path]) -> tuple[dict, dict, dict]:
    refs, regions, systems = {}, {}, {}
    for path in paths:
        with path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
        tag = path.parent.name
        for col in rows[0]:
            if col in SKIP:
                continue
            name = col if col == "greedy" else f"{tag}: {col}"
            systems[name] = {r["id"]: strict(r[col]) for r in rows}
        for r in rows:
            refs[r["id"]] = strict(r["ref"])
            regions[r["id"]] = r["region"]
    return refs, regions, systems


def stats(ids, refs, hyps, vocab) -> dict:
    s = dict(iv_ref=0, iv_ok=0, oov_ref=0, oov_ok=0, out=0, out_oov=0, out_oov_ok=0)
    for i in ids:
        ref_w, hyp_w = refs[i].split(), hyps[i].split()
        for r, h in align(ref_w, hyp_w):
            if r is not None:
                key = "iv" if r in vocab else "oov"
                s[f"{key}_ref"] += 1
                s[f"{key}_ok"] += r == h
            if h is not None:
                s["out"] += 1
                if h not in vocab:
                    s["out_oov"] += 1
                    s["out_oov_ok"] += r == h
    pct = lambda a, b: round(100.0 * a / b, 2) if b else None
    return {
        "ref_oov_rate": pct(s["oov_ref"], s["oov_ref"] + s["iv_ref"]),
        "in_vocab_word_accuracy": pct(s["iv_ok"], s["iv_ref"]),
        "oov_word_accuracy": pct(s["oov_ok"], s["oov_ref"]),
        "output_oov_rate": pct(s["out_oov"], s["out"]),
        "output_oov_correct": pct(s["out_oov_ok"], s["out_oov"]),
        **s,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-text", type=Path, required=True)
    p.add_argument("--hyps", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, default=Path("lm_work/analysis.txt"))
    args = p.parse_args()

    vocab = {w for l in args.train_text.read_text(encoding="utf-8").splitlines() for w in strict(l).split()}
    refs, regions, systems = load(args.hyps)
    ids = sorted(refs)
    overall = {name: stats(ids, refs, hyps, vocab) for name, hyps in systems.items()}
    by_region = {}
    for reg in sorted(set(regions.values())):
        sel = [i for i in ids if regions[i] == reg]
        by_region[reg] = {name: stats(sel, refs, hyps, vocab) for name, hyps in systems.items()}

    lines = [f"Training vocabulary: {len(vocab)} distinct words. Test clips: {len(ids)}.",
             f"Reference words not in the training vocabulary (OOV): "
             f"{next(iter(overall.values()))['ref_oov_rate']}%", "",
             f"{'system':44s}{'in-vocab acc':>13s}{'OOV acc':>9s}{'out OOV':>9s}{'OOV ok':>8s}",
             "(word accuracy from the alignment; 'out OOV' = output words not in the training vocabulary,"
             " 'OOV ok' = share of those that match the reference)"]
    for name, s in overall.items():
        lines.append(f"{name[:44]:44s}{s['in_vocab_word_accuracy']:12.2f}%{s['oov_word_accuracy']:8.2f}%"
                     f"{s['output_oov_rate']:8.2f}%{(s['output_oov_correct'] or 0):7.2f}%")
    lines += ["", "Per region: reference OOV rate, then OOV-word accuracy per system", ""]
    names = list(systems)
    lines.append(f"{'region':14s}{'ref OOV':>8s}" + "".join(f"{n[-18:]:>20s}" for n in names))
    for reg, d in by_region.items():
        first = next(iter(d.values()))
        lines.append(f"{reg:14s}{first['ref_oov_rate']:7.2f}%"
                     + "".join(f"{(d[n]['oov_word_accuracy'] or 0):19.2f}%" for n in names))
    text = "\n".join(lines)
    print(text)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text + "\n", encoding="utf-8")
    args.out.with_suffix(".json").write_text(json.dumps({"overall": overall, "per_region": by_region},
                                                        indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote {args.out} and {args.out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
