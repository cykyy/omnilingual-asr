"""Check that pyctcdecode + KenLM + decode_lm.py work, without the model or GPU.

It builds fake model scores from real Bangla transcripts: every frame points at
the right letter, but some letters are swapped for a wrong one (the right one
is a close second). A small LM trained on other transcripts should repair many
of those words. The size of the gain here means nothing; it only shows the
pipeline runs end to end and the LM is actually used.

    python scripts/lm/selftest.py
"""

from __future__ import annotations

import collections
import json
import math
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lm_metrics import make_unit_splitter, token_line  # noqa: E402
DEFAULT_TEXT = HERE.parents[1] / "eval_step10000/ws_1.e4249f83/transcriptions/rank_0.ref.txt"
REGIONS = ["barishal", "sylhet", "chittagong"]


def write_toy_arpa(lines: list[str], path: Path) -> None:
    """Bigram ARPA with add-one bigrams and zero backoff. Good enough to load."""
    uni = collections.Counter()
    bi = collections.Counter()
    for line in lines:
        words = ["<s>"] + line.split() + ["</s>"]
        uni.update(words)
        bi.update(zip(words, words[1:]))
    total = sum(uni.values())
    vocab = sorted(uni)
    with path.open("w", encoding="utf-8") as f:
        f.write(f"\\data\\\nngram 1={len(vocab) + 1}\nngram 2={len(bi)}\n\n\\1-grams:\n")
        f.write(f"{math.log10(0.5 / total):.6f}\t<unk>\t0\n")
        for w in vocab:
            p = -99.0 if w == "<s>" else math.log10(uni[w] / total)
            f.write(f"{p:.6f}\t{w}\t0\n")
        f.write("\n\\2-grams:\n")
        for (a, b), c in bi.items():
            f.write(f"{math.log10((c + 1) / (uni[a] + len(vocab))):.6f}\t{a} {b}\n")
        f.write("\n\\end\\\n")


def fake_split(lines, labels, rng, swap_p=0.12):
    index = {l: i for i, l in enumerate(labels)}
    letters = [i for i, l in enumerate(labels) if l not in ("", " ")]
    chunks, greedy = [], []
    for line in lines:
        frames, hyp = [], []
        for ch in line:
            target = index[ch]
            shown = target
            if ch != " " and rng.random() < swap_p:
                shown = rng.choice(letters)
            for t in (shown, 0):  # letter frame, then a blank frame
                row = np.full(len(labels), -12.0)
                row[t] = -0.1
                if t == shown and shown != target:
                    row[target] = -1.2  # the right letter is a close second
                frames.append(row)
            hyp.append(labels[shown])
        chunks.append(np.array(frames, dtype=np.float16))
        greedy.append(" ".join("".join(hyp).split()))
    offsets = np.cumsum([0] + [c.shape[0] for c in chunks])
    return {
        "logprobs": np.concatenate(chunks),
        "offsets": offsets,
        "ids": np.array([f"x_{REGIONS[i % 3]}_{i:04d}" for i in range(len(lines))]),
        "refs": np.array(lines),
        "greedy": np.array(greedy),
        "regions": np.array([REGIONS[i % 3] for i in range(len(lines))]),
    }


def main() -> None:
    text = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_TEXT
    lines = [" ".join(l.split()) for l in text.read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = random.Random(0)
    rng.shuffle(lines)
    lm_lines, valid, test = lines[:1500], lines[1500:1560], lines[1560:1620]

    chars = sorted({c for l in lines for c in l} - {" "})
    labels = ["", " "] + chars

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        logits = tmp / "logits"
        logits.mkdir()
        (logits / "labels.json").write_text(json.dumps({"labels": labels}, ensure_ascii=False))
        np.savez(logits / "valid.npz", **fake_split(valid, labels, rng))
        np.savez(logits / "test.npz", **fake_split(test, labels, rng))

        lm_dir = tmp / "toy_lm"
        lm_dir.mkdir()
        write_toy_arpa(lm_lines, lm_dir / "lm.arpa")
        words = collections.Counter(w for l in lm_lines for w in l.split())
        (lm_dir / "unigrams.txt").write_text("\n".join(words) + "\n", encoding="utf-8")

        # Token-level LM over the same text ("আ ম ি | য া ব"), for the lexicon-free decoder.
        tok_dir = tmp / "toy_token_lm"
        tok_dir.mkdir()
        split_units = make_unit_splitter(labels)
        write_toy_arpa([token_line(l, split_units) for l in lm_lines], tok_dir / "lm.arpa")
        (tok_dir / "lm_info.json").write_text(json.dumps({"unit": "token", "order": 2}))

        subprocess.run(
            [sys.executable, str(HERE / "decode_lm.py"), "--logits-dir", str(logits),
             "--lm", str(lm_dir / "lm.arpa"), str(tok_dir / "lm.arpa"),
             "--out-dir", str(tmp / "results"),
             "--alphas", "0", "0.5", "1.0", "--betas", "0", "1.0",
             "--token-alphas", "0.1", "0.3", "0.6", "--token-betas", "0", "2.0",
             "--tune-limit", "0", "--beam-width", "32", "--nbest", "8", "--workers", "2"],
            check=True,
        )
        metrics = json.loads((tmp / "results/metrics.json").read_text())
        wer = {name: m["wer"] for name, m in metrics["test"].items()}
        greedy_wer = wer["greedy (thesis setup)"]
        checks = {
            "word LM beats greedy": wer["beam + word LM"] < greedy_wer,
            "token LM beats greedy": wer["beam + token LM"] < greedy_wer,
        }
        for kind in ("word", "token", "nolm"):
            for split in ("valid", "test"):
                f = tmp / "results" / f"nbest_{kind}_{split}.jsonl"
                rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines()]
                checks[f"{f.name} complete"] = len(rows) == 60 and all(r["hyps"] for r in rows)

        # Neural LM (tiny, 2 epochs) and n-best rescoring.
        (tmp / "train.wrd").write_text("\n".join(lm_lines) + "\n", encoding="utf-8")
        (tmp / "valid.wrd").write_text("\n".join(valid) + "\n", encoding="utf-8")
        subprocess.run(
            [sys.executable, str(HERE / "nlm.py"), "--train-text", str(tmp / "train.wrd"),
             "--valid-text", str(tmp / "valid.wrd"), "--labels", str(logits / "labels.json"),
             "--out-dir", str(tmp / "nlm"), "--emb", "32", "--hidden", "64", "--epochs", "2",
             "--device", "cpu"],
            check=True,
        )
        subprocess.run(
            [sys.executable, str(HERE / "rescore_nbest.py"), "--logits-dir", str(logits),
             "--nbest-dir", str(tmp / "results"), "--word-lm", str(lm_dir / "lm.arpa"),
             "--token-lm", str(tok_dir / "lm.arpa"), "--nlm", str(tmp / "nlm"),
             "--out-dir", str(tmp / "rescore"), "--n-random", "300"],
            check=True,
        )
        rs = {n: m["wer"] for n, m in json.loads((tmp / "rescore/metrics.json").read_text())["test"].items()}
        oracle = rs["n-best oracle (lower bound)"]
        checks["rescoring beats greedy"] = rs["n-gram + neural LM rescoring"] < greedy_wer
        checks["n-best oracle is the lowest"] = all(oracle <= v + 1e-9 for v in rs.values())
        rescored = [json.loads(l) for l in (tmp / "rescore/rescored_test.jsonl").read_text().splitlines()]
        checks["rescored_test.jsonl complete"] = len(rescored) == 60 and all(
            r["scores"] == sorted(r["scores"], reverse=True) for r in rescored)
        wer.update({f"rescore: {n}": v for n, v in rs.items()})

        # LLM correction with two mock "models" (each answers with the top hypothesis; no API call).
        llm_cmd = [sys.executable, str(HERE / "llm_correct.py"), "--rescored-dir", str(tmp / "rescore"),
                   "--labels", str(logits / "labels.json"), "--train-text", str(tmp / "train.wrd"),
                   "--models", "mock:model-a", "mock:model-b", "--test-all-models",
                   "--tune-limit", "20", "--shots", "3", "--exclude-smoke", "0", "--workers", "2",
                   "--out-dir", str(tmp / "llm")]
        subprocess.run(llm_cmd, check=True)
        llm = json.loads((tmp / "llm/metrics.json").read_text())
        resc_wer = llm["test"]["rescored top hypothesis"]["wer"]
        llm_rows = {n: m for n, m in llm["test"].items() if n.startswith("LLM: ")}
        checks["two mock models compared on validation"] = len(llm["tuning"]) == 5
        checks["each mock model run on test"] = len(llm_rows) == 2
        checks["mock LLM equals rescored top"] = all(abs(m["wer"] - resc_wer) < 1e-9 for m in llm_rows.values())
        checks["mock LLM all answers parsed"] = all(d["status"] == {"ok": 60} for d in llm["diagnostics"].values())
        checks["examples never come from the tuning clips"] = not (
            {i for v in llm["settings"]["examples"].values() for i in v} & set(llm["settings"]["tuning_clip_ids"]))
        checks["no repairs or damage when nothing changes"] = all(
            d["repaired_words"] == 0 and d["damaged_words"] == 0 for d in llm["diagnostics"].values())
        smoke = subprocess.run(
            [a if a != str(tmp / "llm") else str(tmp / "llm_smoke") for a in llm_cmd]
            + ["--tune-limit", "5", "--validation-only"],
            check=True, capture_output=True, text=True,
        )
        checks["--validation-only stops before test"] = (
            "Stopped before test" in smoke.stdout and not (tmp / "llm_smoke/metrics.json").exists())
        # Resume: a second run must make no new calls.
        n_lines = len((tmp / "llm/responses.jsonl").read_text().splitlines())
        subprocess.run(llm_cmd, check=True, stdout=subprocess.DEVNULL)
        checks["LLM run resumes from saved answers"] = n_lines == len(
            (tmp / "llm/responses.jsonl").read_text().splitlines())

        # Vocabulary analysis over every system's test output.
        subprocess.run(
            [sys.executable, str(HERE / "analyze.py"), "--train-text", str(tmp / "train.wrd"),
             "--hyps", str(tmp / "results/test_hyps.tsv"), str(tmp / "rescore/test_hyps.tsv"),
             str(tmp / "llm/test_hyps.tsv"), "--out", str(tmp / "analysis.txt")],
            check=True,
        )
        an = json.loads((tmp / "analysis.json").read_text())["overall"]
        word_sys = next(s for n, s in an.items() if n.endswith("beam + word LM"))
        greedy_sys = an["greedy"]
        checks["analysis ran; word LM outputs fewer OOV words than greedy"] = (
            word_sys["output_oov_rate"] < greedy_sys["output_oov_rate"])

        for name, ok in checks.items():
            print(f"  {'ok  ' if ok else 'FAIL'} {name}")
        ok = all(checks.values())
        print(f"\nSELFTEST {'PASSED' if ok else 'FAILED'}: greedy WER {greedy_wer:.2f}% -> "
              f"word LM {wer['beam + word LM']:.2f}%, token LM {wer['beam + token LM']:.2f}%")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
