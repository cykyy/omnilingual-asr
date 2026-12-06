"""Step 3 (CPU is fine): beam-search decoding with n-gram LMs.

Reads the scores saved by dump_logits.py and compares, on the test split:

* greedy decoding (the thesis setup);
* beam search without an LM;
* beam search + a word n-gram (pyctcdecode). Words not in the LM's training
  text only get a fixed penalty (--unk-score-offset);
* beam search + a token n-gram (flashlight, lexicon-free). It works on the
  model's own letters, so it also scores words it has never seen.

Each LM kind is tuned separately on the validation split only (LM file, LM
weight alpha, word bonus beta); the test split is decoded once with each kind's
best setting. Each LM's kind is read from the lm_info.json that build_lm.py
writes next to it (no lm_info.json = word LM).

It also saves the top --nbest hypotheses of each tuned system for every valid
and test clip (nbest_<kind>_<split>.jsonl), for rescore_nbest.py and
llm_correct.py.

    python scripts/lm/decode_lm.py \
        --logits-dir lm_work/logits \
        --lm lm_work/lm_word_raw_4/lm.4gram.bin lm_work/lm_token_raw_6/lm.6gram.bin \
        --out-dir lm_work/results

Outputs in --out-dir: tuning_grid.csv, test_hyps.tsv, metrics.json, report.txt,
nbest_*.jsonl.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lm_metrics import (  # noqa: E402
    METRICS,
    WORD_SEP,
    format_table,
    make_unit_splitter,
    paired_bootstrap,
    strict,
    summarize,
    utterance_errors,
)

BLANK = "<blank>"

# Set in the parent right before forking the worker pool, so workers share
# them without pickling (fork start method).
_LOGITS: list[np.ndarray] = []
_DECODER = None
_K = 1


def lm_kind(lm_path: Path) -> str:
    info = lm_path.parent / "lm_info.json"
    if info.exists():
        return json.loads(info.read_text(encoding="utf-8")).get("unit", "word")
    return "word"


class WordDecoder:
    """pyctcdecode with an optional word-level KenLM."""

    def __init__(self, labels, lm_path, alpha, beta, unk_offset, beam_width):
        from pyctcdecode import build_ctcdecoder

        self.beam_width = beam_width
        if lm_path is None:
            self.dec = build_ctcdecoder(labels)
            return
        unigram_file = lm_path.parent / "unigrams.txt"
        unigrams = unigram_file.read_text(encoding="utf-8").split() if unigram_file.exists() else None
        self.dec = build_ctcdecoder(labels, kenlm_model_path=str(lm_path), unigrams=unigrams,
                                    alpha=alpha, beta=beta, unk_score_offset=unk_offset)

    def nbest(self, lp: np.ndarray, k: int) -> list[str]:
        beams = self.dec.decode_beams(lp.astype(np.float32), beam_width=self.beam_width)
        out: list[str] = []
        for beam in beams:
            text = strict(beam[0])
            if text not in out:
                out.append(text)
            if len(out) == k:
                break
        return out or [""]


class TokenDecoder:
    """flashlight lexicon-free beam search with a token-level KenLM."""

    def __init__(self, labels, lm_path, alpha, beta, unk_offset, beam_width, nbest=1):
        import torch
        from torchaudio.models.decoder import ctc_decoder

        torch.set_num_threads(1)
        self.tokens = [BLANK if l == "" else WORD_SEP if l == " " else l for l in labels]
        self.dec = ctc_decoder(
            lexicon=None, tokens=self.tokens, lm=str(lm_path) if lm_path else None,
            # Lexicon-free mode has no word-insertion score; the LM charges every letter while
            # blanks are free, so the bonus goes on the word boundary (sil_score) instead.
            nbest=nbest, beam_size=beam_width, lm_weight=alpha, word_score=0.0,
            unk_score=unk_offset, sil_score=beta, blank_token=BLANK, sil_token=WORD_SEP,
            log_add=False,
        )
        self.nbest_size = nbest

    def nbest(self, lp: np.ndarray, k: int) -> list[str]:
        import torch

        emissions = torch.from_numpy(lp.astype(np.float32)).unsqueeze(0)
        hyps = self.dec(emissions)[0]
        out: list[str] = []
        for h in hyps:
            toks = self.dec.idxs_to_tokens(h.tokens)
            text = strict("".join(" " if t == WORD_SEP else t for t in toks if t != BLANK))
            if text not in out:
                out.append(text)
            if len(out) == k:
                break
        return out or [""]


def make_decoder(kind, labels, lm_path, alpha, beta, unk_offset, beam_width, nbest=1):
    if kind == "token":
        return TokenDecoder(labels, lm_path, alpha, beta, unk_offset, beam_width, nbest)
    return WordDecoder(labels, lm_path, alpha, beta, unk_offset, beam_width)


def _nbest_one(i: int) -> list[str]:
    return _DECODER.nbest(_LOGITS[i], _K)


def decode_all(decoder, logits, indices, workers: int, k: int = 1) -> list[list[str]]:
    global _LOGITS, _DECODER, _K
    _LOGITS, _DECODER, _K = logits, decoder, k
    if workers <= 1:
        return [_nbest_one(i) for i in indices]
    ctx = mp.get_context("fork")
    with ctx.Pool(workers) as pool:
        return pool.map(_nbest_one, indices, chunksize=max(1, len(indices) // (workers * 4)))


def load_split(logits_dir: Path, split: str) -> dict:
    data = np.load(logits_dir / f"{split}.npz")
    offsets = data["offsets"]
    lp = data["logprobs"]
    return {
        "logits": [lp[offsets[i] : offsets[i + 1]] for i in range(len(offsets) - 1)],
        "ids": data["ids"].tolist(),
        "refs": data["refs"].tolist(),
        "greedy": data["greedy"].tolist(),
        "regions": data["regions"].tolist(),
    }


def score(refs, hyps, split_units):
    return [utterance_errors(r, h, split_units) for r, h in zip(refs, hyps)]


def write_nbest(path: Path, split: dict, nbests: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for i, hyps in enumerate(nbests):
            f.write(json.dumps({"id": split["ids"][i], "region": split["regions"][i],
                                "ref": split["refs"][i], "greedy": split["greedy"][i],
                                "hyps": hyps}, ensure_ascii=False) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--logits-dir", type=Path, default=Path("lm_work/logits"))
    p.add_argument("--lm", type=Path, nargs="+", required=True, help=".bin or .arpa from build_lm.py")
    p.add_argument("--out-dir", type=Path, default=Path("lm_work/results"))
    p.add_argument("--tune-split", default="valid")
    p.add_argument("--test-split", default="test")
    p.add_argument("--tune-limit", type=int, default=600, help="valid clips used for the grid (0 = all)")
    p.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0, 1.5],
                   help="word-LM weights to try")
    p.add_argument("--betas", type=float, nargs="+", default=[-1.0, 0.0, 1.0, 2.0, 3.0],
                   help="word-LM word bonuses to try")
    p.add_argument("--token-alphas", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.3, 0.5],
                   help="token-LM weights to try (small: the LM scores every letter)")
    p.add_argument("--token-betas", type=float, nargs="+", default=[0.0, 1.0],
                   help="token-LM bonuses per word boundary to try. The lexicon-free decoder has no\n                   per-letter bonus, so a letter LM in the first pass tends to delete; its main use\n                   is as a rescoring feature (rescore_nbest.py)")
    p.add_argument("--tune-metric", choices=[k for k, _ in METRICS], default="wer")
    p.add_argument("--beam-width", type=int, default=64)
    p.add_argument("--unk-score-offset", type=float, default=-10.0)
    p.add_argument("--nbest", type=int, default=16, help="hypotheses saved per clip (0 = none)")
    p.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 1))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    meta = json.loads((args.logits_dir / "labels.json").read_text(encoding="utf-8"))
    labels = meta["labels"]
    split_units = make_unit_splitter(labels)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    kinds = {lm: lm_kind(lm) for lm in args.lm}

    tune = load_split(args.logits_dir, args.tune_split)
    rng = np.random.default_rng(args.seed)
    tune_idx = list(range(len(tune["ids"])))
    if args.tune_limit and args.tune_limit < len(tune_idx):
        tune_idx = sorted(rng.choice(tune_idx, size=args.tune_limit, replace=False).tolist())
    tune_refs = [tune["refs"][i] for i in tune_idx]
    print(f"Tuning on {len(tune_idx)} {args.tune_split} clips; metric = {args.tune_metric}")

    grid_rows = []
    best: dict[str, tuple] = {}  # kind -> (score, lm, alpha, beta)
    for lm, kind in kinds.items():
        alphas = args.token_alphas if kind == "token" else args.alphas
        betas = args.token_betas if kind == "token" else args.betas
        for alpha in alphas:
            for beta in betas:
                t0 = time.time()
                dec = make_decoder(kind, labels, lm, alpha, beta, args.unk_score_offset, args.beam_width)
                hyps = [h[0] for h in decode_all(dec, tune["logits"], tune_idx, args.workers)]
                m = summarize(score(tune_refs, hyps, split_units))
                grid_rows.append({"lm": str(lm), "kind": kind, "alpha": alpha, "beta": beta, **m})
                print(f"  {kind:5s} {lm.parent.name:>18s} a={alpha:<5} b={beta:<5} "
                      + " ".join(f"{k}={m[k]:.2f}" for k, _ in METRICS)
                      + f"  ({time.time() - t0:.0f}s)")
                if kind not in best or m[args.tune_metric] < best[kind][0]:
                    best[kind] = (m[args.tune_metric], lm, alpha, beta)

    with (args.out_dir / "tuning_grid.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(grid_rows[0]))
        w.writeheader()
        w.writerows(grid_rows)
    for kind, (s, lm, a, b) in best.items():
        print(f"Best {kind} LM on {args.tune_split}: {lm} alpha={a} beta={b} ({args.tune_metric} {s:.2f})")

    # Test: decoded once per system, with the setting chosen on validation.
    test = load_split(args.logits_dir, args.test_split)
    idx = list(range(len(test["ids"])))
    k = max(1, args.nbest)
    all_tune = list(range(len(tune["ids"])))
    # Beam search without an LM: a row of its own, and (with --nbest) open-vocabulary
    # candidates for the rescorer, since the word LM's beams lean towards known words.
    nolm = make_decoder("word", labels, None, 0, 0, 0, args.beam_width)
    systems = {"beam, no LM": decode_all(nolm, test["logits"], idx, args.workers, k)}
    if args.nbest:
        write_nbest(args.out_dir / f"nbest_nolm_{args.test_split}.jsonl", test, systems["beam, no LM"])
        write_nbest(args.out_dir / f"nbest_nolm_{args.tune_split}.jsonl", tune,
                    decode_all(nolm, tune["logits"], all_tune, args.workers, k))
    for kind, (_, lm, a, b) in best.items():
        dec = make_decoder(kind, labels, lm, a, b, args.unk_score_offset, args.beam_width, k)
        test_nbest = decode_all(dec, test["logits"], idx, args.workers, k)
        systems[f"beam + {kind} LM"] = test_nbest
        if args.nbest:
            write_nbest(args.out_dir / f"nbest_{kind}_{args.test_split}.jsonl", test, test_nbest)
            # The full validation split, for tuning the rescorer and LLM correction.
            write_nbest(args.out_dir / f"nbest_{kind}_{args.tune_split}.jsonl", tune,
                        decode_all(dec, tune["logits"], all_tune, args.workers, k))

    rows = {"greedy (thesis setup)": score(test["refs"], test["greedy"], split_units)}
    for name, nb in systems.items():
        rows[name] = score(test["refs"], [h[0] for h in nb], split_units)
    overall = {name: summarize(r) for name, r in rows.items()}
    base = rows["greedy (thesis setup)"]
    deltas = {name: {key: paired_bootstrap(base, r, key=key, seed=args.seed) for key, _ in METRICS}
              for name, r in rows.items() if name != "greedy (thesis setup)"}

    regions = sorted(set(test["regions"]))
    per_region = {}
    for reg in regions:
        sel = [i for i, r in enumerate(test["regions"]) if r == reg]
        per_region[reg] = {"clips": len(sel),
                           **{name: summarize([r[i] for i in sel]) for name, r in rows.items()}}

    cols = list(systems)
    with (args.out_dir / "test_hyps.tsv").open("w", encoding="utf-8") as f:
        f.write("\t".join(["id", "region", "ref", "greedy"] + cols) + "\n")
        for i in idx:
            f.write("\t".join([test["ids"][i], test["regions"][i], test["refs"][i], test["greedy"][i]]
                              + [systems[c][i][0] for c in cols]) + "\n")

    report = [f"Test split: {args.test_split}, {len(idx)} clips"]
    for kind, (_, lm, a, b) in best.items():
        report.append(f"{kind} LM chosen on {args.tune_split} ({len(tune_idx)} clips, by "
                      f"{args.tune_metric}): {lm}, alpha={a}, beta={b}, beam={args.beam_width}")
    report += ["", format_table(overall), "",
               f"{'system':34s}{'subs':>10s}{'dels':>10s}{'ins':>10s}   (% of reference words)"]
    for name, m in overall.items():
        report.append(f"{name:34s}{m['sub']:9.2f}%{m['del']:9.2f}%{m['ins']:9.2f}%")
    report += ["", "Change from greedy (points; negative = better), paired bootstrap 95% CI:"]
    for name, d in deltas.items():
        report.append(f"  {name}")
        for key, label in METRICS:
            mean, lo, hi = d[key]
            report.append(f"    {label:16s} {mean:+.2f}  [{lo:+.2f}, {hi:+.2f}]")
    names = list(rows)
    report += ["", "WER per region:", f"{'region':14s}{'clips':>6s}" + "".join(f"{n[:18]:>20s}" for n in names)]
    for reg, d in per_region.items():
        report.append(f"{reg:14s}{d['clips']:6d}" + "".join(f"{d[n]['wer']:19.2f}%" for n in names))
    text = "\n".join(report)
    print("\n" + text)
    (args.out_dir / "report.txt").write_text(text + "\n", encoding="utf-8")
    (args.out_dir / "metrics.json").write_text(json.dumps({
        "chosen": {kind: {"lm": str(lm), "alpha": a, "beta": b, "tune_score": s}
                   for kind, (s, lm, a, b) in best.items()},
        "settings": {"beam_width": args.beam_width, "tuned_on": args.tune_split,
                     "tune_clips": len(tune_idx), "tune_metric": args.tune_metric,
                     "unk_score_offset": args.unk_score_offset, "nbest": args.nbest},
        "test": overall,
        "bootstrap_delta_vs_greedy": {n: {key: dict(zip(("mean", "lo", "hi"), v)) for key, v in d.items()}
                                      for n, d in deltas.items()},
        "per_region": per_region,
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote {args.out_dir}/report.txt, metrics.json, test_hyps.tsv, tuning_grid.csv"
          + (", nbest_*.jsonl" if args.nbest else ""))


if __name__ == "__main__":
    main()
