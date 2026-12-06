"""Step 4 (CPU is fine): rescore the pooled n-best lists.

For each clip, pools every hypothesis that decode_lm.py saved (word-LM and
token-LM beams, nbest_*_<split>.jsonl) plus the greedy output, and scores each
one with:

* am     the CTC model's own log-likelihood of the text (from the saved scores);
* word   word n-gram log-probability (KenLM);
* token  token n-gram log-probability (KenLM over model units);
* nlm    neural LM log-probability (nlm.py), if --nlm is given;
* words  number of words (a length bonus).

The final score is am + w_word*word + w_token*token + w_nlm*nlm + w_len*words.
The weights are chosen on the validation split only (random search, then
coordinate refinement); the test split is rescored once. Two settings are
reported: n-grams only, and n-grams + neural LM.

    python scripts/lm/rescore_nbest.py \
        --logits-dir lm_work/logits --nbest-dir lm_work/results \
        --word-lm lm_work/lm_word_raw_4/lm.4gram.bin \
        --token-lm lm_work/lm_token_raw_6/lm.6gram.bin \
        --nlm lm_work/nlm --out-dir lm_work/rescore

Outputs in --out-dir: report.txt, metrics.json, test_hyps.tsv, and
rescored_<split>.jsonl (each clip's hypotheses sorted by the final score, with
their features) for llm_correct.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lm_metrics import (  # noqa: E402
    METRICS,
    edit_distance,
    format_table,
    make_unit_splitter,
    paired_bootstrap,
    strict,
    summarize,
    token_line,
    utterance_errors,
)

FEATURES = ("word", "token", "nlm", "words")
RANGES = {"word": (0.0, 3.0), "token": (0.0, 3.0), "nlm": (0.0, 2.0), "words": (-3.0, 5.0)}
LOG10 = np.log(10.0)


def load_logits(logits_dir: Path, split: str) -> dict:
    data = np.load(logits_dir / f"{split}.npz")
    offsets, lp = data["offsets"], data["logprobs"]
    ids = data["ids"].tolist()
    return {ids[i]: lp[offsets[i] : offsets[i + 1]] for i in range(len(ids))}


def load_pool(nbest_dir: Path, split: str) -> list[dict]:
    """Union of all nbest_*_<split>.jsonl files plus greedy, in a fixed order."""
    files = sorted(nbest_dir.glob(f"nbest_*_{split}.jsonl"))
    if not files:
        raise SystemExit(f"No nbest_*_{split}.jsonl in {nbest_dir}; run decode_lm.py with --nbest.")
    clips: dict[str, dict] = {}
    first_pass: dict[str, dict[str, str]] = {}
    for f in files:
        kind = f.name[len("nbest_") : -len(f"_{split}.jsonl")]
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            c = clips.setdefault(r["id"], {"id": r["id"], "region": r["region"], "ref": r["ref"],
                                           "greedy": r["greedy"], "hyps": []})
            first_pass.setdefault(r["id"], {})[kind] = r["hyps"][0]
            for h in r["hyps"]:
                if h not in c["hyps"]:
                    c["hyps"].append(h)
    for c in clips.values():
        g = strict(c["greedy"])
        if g not in c["hyps"]:
            c["hyps"].append(g)
        c["first_pass"] = first_pass[c["id"]]
    return list(clips.values())


def am_scores(lp: np.ndarray, hyps: list[str], split_units, index: dict[str, int]) -> list[float]:
    """CTC log-likelihood of each hypothesis given the saved log-probabilities."""
    out = [-1e9] * len(hyps)
    targets, keep = [], []
    for j, h in enumerate(hyps):
        units = split_units(h)
        if all(u in index for u in units):
            targets.append([index[u] for u in units])
            keep.append(j)
    if not keep:
        return out
    t = torch.from_numpy(lp.astype(np.float32))  # (T, C)
    T = t.shape[0]
    log_probs = t.unsqueeze(1).expand(T, len(keep), t.shape[1]).contiguous()
    flat = torch.tensor([i for tg in targets for i in tg], dtype=torch.long)
    lengths = torch.tensor([len(tg) for tg in targets], dtype=torch.long)
    loss = F.ctc_loss(log_probs, flat, torch.full((len(keep),), T, dtype=torch.long), lengths,
                      blank=0, reduction="none", zero_infinity=True)
    for j, l, n in zip(keep, loss.tolist(), lengths.tolist()):
        out[j] = -l if (l > 0 or n == 0) else -1e9  # zero_infinity maps impossible to 0
    return out


def build_features(pool, logits, labels, word_lm, token_lm, nlm) -> None:
    """Adds c["feat"] (K x 5: am, word, token, nlm, words) and c["err"] to each clip."""
    import kenlm

    split_units = make_unit_splitter(labels)
    index = {l: i for i, l in enumerate(labels) if l != ""}
    wlm = kenlm.Model(str(word_lm)) if word_lm else None
    tlm = kenlm.Model(str(token_lm)) if token_lm else None
    all_hyps = [h for c in pool for h in c["hyps"]]
    nlm_scores = iter(nlm.score(all_hyps)) if nlm else None
    for n, c in enumerate(pool):
        am = am_scores(logits[c["id"]], c["hyps"], split_units, index)
        rows = []
        for j, h in enumerate(c["hyps"]):
            rows.append([
                am[j],
                wlm.score(h, bos=True, eos=True) * LOG10 if wlm else 0.0,
                tlm.score(token_line(h, split_units), bos=True, eos=True) * LOG10 if tlm else 0.0,
                next(nlm_scores) if nlm else 0.0,
                float(len(h.split())),
            ])
        c["feat"] = np.array(rows, dtype=np.float64)
        ref = strict(c["ref"]).split()
        c["err"] = np.array([edit_distance(ref, h.split()) for h in c["hyps"]], dtype=np.int64)
        c["nref"] = len(ref)
        if (n + 1) % 500 == 0:
            print(f"  features: {n + 1}/{len(pool)} clips")


def stack(pool):
    K = max(len(c["hyps"]) for c in pool)
    feat = np.zeros((len(pool), K, 5))
    err = np.zeros((len(pool), K), dtype=np.int64)
    mask = np.zeros((len(pool), K), dtype=bool)
    for i, c in enumerate(pool):
        k = len(c["hyps"])
        feat[i, :k], err[i, :k], mask[i, :k] = c["feat"], c["err"], True
    return feat, err, mask, sum(c["nref"] for c in pool)


def choose(feat, mask, w: np.ndarray) -> np.ndarray:
    s = feat[..., 0] + feat[..., 1:] @ w
    s[~mask] = -np.inf
    return s.argmax(-1)


def wer_of(feat, err, mask, nref, w) -> float:
    pick = choose(feat, mask, w)
    return 100.0 * err[np.arange(len(pick)), pick].sum() / max(nref, 1)


def tune(feat, err, mask, nref, active: list[str], n_random: int, seed: int) -> tuple[np.ndarray, float]:
    """Random search over the active weights, then coordinate refinement."""
    rng = np.random.default_rng(seed)
    act = [FEATURES.index(f) for f in active]
    best_w = np.zeros(len(FEATURES))
    best = wer_of(feat, err, mask, nref, best_w)
    for _ in range(n_random):
        w = np.zeros(len(FEATURES))
        for i in act:
            lo, hi = RANGES[FEATURES[i]]
            w[i] = rng.uniform(lo, hi)
        s = wer_of(feat, err, mask, nref, w)
        if s < best:
            best, best_w = s, w
    step = {i: (RANGES[FEATURES[i]][1] - RANGES[FEATURES[i]][0]) / 10 for i in act}
    for _ in range(6):
        improved = False
        for i in act:
            for delta in (-step[i], step[i]):
                w = best_w.copy()
                w[i] = np.clip(w[i] + delta, *RANGES[FEATURES[i]])
                s = wer_of(feat, err, mask, nref, w)
                if s < best:
                    best, best_w, improved = s, w, True
        if not improved:
            step = {i: v / 2 for i, v in step.items()}
    return best_w, best


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--logits-dir", type=Path, default=Path("lm_work/logits"))
    p.add_argument("--nbest-dir", type=Path, default=Path("lm_work/results"))
    p.add_argument("--word-lm", type=Path, default=None)
    p.add_argument("--token-lm", type=Path, default=None)
    p.add_argument("--nlm", type=Path, default=None, help="directory written by nlm.py")
    p.add_argument("--out-dir", type=Path, default=Path("lm_work/rescore"))
    p.add_argument("--tune-split", default="valid")
    p.add_argument("--test-split", default="test")
    p.add_argument("--n-random", type=int, default=3000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    labels = json.loads((args.logits_dir / "labels.json").read_text(encoding="utf-8"))["labels"]
    split_units = make_unit_splitter(labels)
    nlm = None
    if args.nlm:
        from nlm import NeuralLM

        nlm = NeuralLM(args.nlm)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pools = {}
    for split in (args.tune_split, args.test_split):
        pools[split] = load_pool(args.nbest_dir, split)
        print(f"{split}: {len(pools[split])} clips, "
              f"{np.mean([len(c['hyps']) for c in pools[split]]):.1f} hypotheses per clip; scoring...")
        build_features(pools[split], load_logits(args.logits_dir, split), labels,
                       args.word_lm, args.token_lm, nlm)

    settings = {"n-gram rescoring": [f for f in ("word", "token") if getattr(args, f"{f}_lm")] + ["words"]}
    if nlm:
        settings["n-gram + neural LM rescoring"] = settings["n-gram rescoring"] + ["nlm"]
    tv = stack(pools[args.tune_split])
    chosen = {}
    for name, active in settings.items():
        w, s = tune(*tv, active, args.n_random, args.seed)
        chosen[name] = {"weights": dict(zip(FEATURES, w.round(4).tolist())), "tune_wer": s}
        print(f"{name}: valid WER {s:.2f}% with " + ", ".join(f"{f}={w[FEATURES.index(f)]:.3f}" for f in active))

    # Test: rescored once with the weights chosen on validation.
    test = pools[args.test_split]
    feat, err, mask, nref = stack(test)
    refs = [c["ref"] for c in test]
    systems = {"greedy (thesis setup)": [c["greedy"] for c in test]}
    for kind in sorted(test[0]["first_pass"]):
        label = "first pass: beam, no LM" if kind == "nolm" else f"first pass: {kind} LM"
        systems[label] = [c["first_pass"][kind] for c in test]
    final_w = None
    for name, d in chosen.items():
        w = np.array([d["weights"][f] for f in FEATURES])
        pick = choose(feat, mask, w)
        systems[name] = [c["hyps"][k] for c, k in zip(test, pick)]
        final_w = w
    oracle = err.copy().astype(float)
    oracle[~mask] = np.inf
    systems["n-best oracle (lower bound)"] = [c["hyps"][k] for c, k in zip(test, oracle.argmin(-1))]

    rows = {n: [utterance_errors(r, h, split_units) for r, h in zip(refs, hyps)] for n, hyps in systems.items()}
    overall = {n: summarize(r) for n, r in rows.items()}
    base = rows["greedy (thesis setup)"]
    deltas = {n: {k: paired_bootstrap(base, r, key=k, seed=args.seed) for k, _ in METRICS}
              for n, r in rows.items() if n in chosen}
    regions = sorted({c["region"] for c in test})
    per_region = {reg: {"clips": sum(c["region"] == reg for c in test),
                        **{n: summarize([r[i] for i, c in enumerate(test) if c["region"] == reg])
                           for n, r in rows.items()}} for reg in regions}

    # Hypotheses sorted by the final (richest) score, for llm_correct.py.
    for split, pool in pools.items():
        f_, _, m_, _ = stack(pool)
        s = f_[..., 0] + f_[..., 1:] @ final_w
        s[~m_] = -np.inf
        with (args.out_dir / f"rescored_{split}.jsonl").open("w", encoding="utf-8") as f:
            for i, c in enumerate(pool):
                order = [int(k) for k in np.argsort(-s[i]) if m_[i, k]]
                f.write(json.dumps({
                    "id": c["id"], "region": c["region"], "ref": c["ref"], "greedy": c["greedy"],
                    "hyps": [c["hyps"][k] for k in order],
                    "scores": [round(float(s[i, k]), 3) for k in order],
                    "features": {name: [round(float(c["feat"][k, j]), 3) for k in order]
                                 for j, name in enumerate(("am",) + FEATURES)},
                }, ensure_ascii=False) + "\n")

    names = list(systems)
    with (args.out_dir / "test_hyps.tsv").open("w", encoding="utf-8") as f:
        f.write("\t".join(["id", "region", "ref"] + names) + "\n")
        for i, c in enumerate(test):
            f.write("\t".join([c["id"], c["region"], c["ref"]] + [systems[n][i] for n in names]) + "\n")
    report = [f"Test split: {args.test_split}, {len(test)} clips; weights chosen on {args.tune_split}", ""]
    for name, d in chosen.items():
        report.append(f"{name}: " + ", ".join(f"{k}={v}" for k, v in d["weights"].items())
                      + f"  (valid WER {d['tune_wer']:.2f}%)")
    report += ["", format_table(overall), "",
               f"{'system':34s}{'subs':>10s}{'dels':>10s}{'ins':>10s}   (% of reference words)"]
    for n, m in overall.items():
        report.append(f"{n:34s}{m['sub']:9.2f}%{m['del']:9.2f}%{m['ins']:9.2f}%")
    report += ["", "Change from greedy (points; negative = better), paired bootstrap 95% CI:"]
    for n, d in deltas.items():
        report.append(f"  {n}")
        for k, label in METRICS:
            mean, lo, hi = d[k]
            report.append(f"    {label:16s} {mean:+.2f}  [{lo:+.2f}, {hi:+.2f}]")
    report += ["", "WER per region:", f"{'region':14s}{'clips':>6s}" + "".join(f"{n[:18]:>20s}" for n in names)]
    for reg, d in per_region.items():
        report.append(f"{reg:14s}{d['clips']:6d}" + "".join(f"{d[n]['wer']:19.2f}%" for n in names))
    text = "\n".join(report)
    print("\n" + text)
    (args.out_dir / "report.txt").write_text(text + "\n", encoding="utf-8")
    (args.out_dir / "metrics.json").write_text(json.dumps({
        "chosen": chosen, "tuned_on": args.tune_split, "test": overall,
        "bootstrap_delta_vs_greedy": {n: {k: dict(zip(("mean", "lo", "hi"), v)) for k, v in d.items()}
                                      for n, d in deltas.items()},
        "per_region": per_region,
        "lms": {"word": str(args.word_lm), "token": str(args.token_lm), "nlm": str(args.nlm)},
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote {args.out_dir}/report.txt, metrics.json, test_hyps.tsv, rescored_*.jsonl")


if __name__ == "__main__":
    main()
