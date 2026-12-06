"""Step 2 (any machine with KenLM): build an n-gram language model.

The LM is trained on training transcripts only. Never add valid or test text:
that leaks the answers and reviewers will reject the result.

Two kinds of LM:

* --unit word (default): a word n-gram, used by pyctcdecode. Words it has not
  seen in training only get a fixed penalty, so it pushes towards known words,
  which matters for dialects with no standard spelling.
* --unit token: an n-gram over the model's own output units (letters and
  signs), with "|" between words. Used by the lexicon-free flashlight decoder,
  so it scores unseen words letter by letter. Needs --labels (labels.json from
  dump_logits.py) to split text the same way the model does. KenLM, pyctcdecode
  and flashlight are built for at most 6-grams, so use orders 4-6.

    python scripts/lm/build_lm.py \
        --text dataset/regspeech12/data_manifest/train.wrd \
        --order 4 --mode raw --out-dir lm_work/lm_word_raw_4

    python scripts/lm/build_lm.py \
        --text dataset/regspeech12/data_manifest/train.wrd \
        --unit token --labels lm_work/logits/labels.json \
        --order 6 --mode raw --out-dir lm_work/lm_token_raw_6

    # Extra dialect text (e.g. Vashantor, Kothon), if the licence allows and it is
    # checked against the test transcripts first:
    python scripts/lm/build_lm.py --text train.wrd extra_dialect.txt ...

--mode raw keeps punctuation, matching strict WER.
--mode nopunct strips punctuation first; it usually helps "WER (no punct)".

Writes lm.<order>gram.bin plus lm_info.json (what kind of LM it is, which
decode_lm.py reads), and unigrams.txt for word LMs.

Needs the KenLM binaries `lmplz` and `build_binary` on PATH, or pass
--kenlm-bin. See scripts/lm/README.md for installation.
"""

from __future__ import annotations

import argparse
import collections
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lm_metrics import WORD_SEP, make_unit_splitter, no_punct, strict, token_line  # noqa: E402


def find_tool(name: str, kenlm_bin: Path | None) -> str:
    if kenlm_bin is not None:
        path = kenlm_bin / name
        if path.exists():
            return str(path)
        raise SystemExit(f"{name} not found in {kenlm_bin}")
    found = shutil.which(name)
    if not found:
        raise SystemExit(f"{name} not found on PATH; build KenLM or pass --kenlm-bin")
    return found


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--text", type=Path, nargs="+", required=True, help="one sentence per line")
    p.add_argument("--order", type=int, default=4)
    p.add_argument("--mode", choices=["raw", "nopunct"], default="raw")
    p.add_argument("--unit", choices=["word", "token"], default="word")
    p.add_argument("--labels", type=Path, default=None, help="labels.json (needed for --unit token)")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--kenlm-bin", type=Path, default=None)
    p.add_argument("--memory", default="20%", help="lmplz -S value")
    args = p.parse_args()

    if args.order > 6:
        raise SystemExit("KenLM (and the decoders that load it) is built for at most 6-grams; use --order 6 or lower.")
    for t in args.text:
        if any(s in t.name for s in ("valid", "test", "dev")):
            raise SystemExit(f"Refusing {t}: LM text must not come from valid or test.")

    clean = no_punct if args.mode == "nopunct" else strict
    lines = []
    for t in args.text:
        for line in t.read_text(encoding="utf-8").splitlines():
            line = clean(line)
            if line:
                lines.append(line)
    if not lines:
        raise SystemExit("No text lines found.")

    info = {"unit": args.unit, "order": args.order, "mode": args.mode,
            "text": [str(t) for t in args.text], "lines": len(lines)}
    if args.unit == "token":
        if args.labels is None:
            raise SystemExit("--unit token needs --labels (labels.json from dump_logits.py)")
        labels = json.loads(args.labels.read_text(encoding="utf-8"))["labels"]
        if WORD_SEP in labels:
            raise SystemExit(f"'{WORD_SEP}' is a model label; pick another word separator.")
        split_units = make_unit_splitter(labels)
        corpus_lines = [token_line(l, split_units) for l in lines]
        info["word_sep"] = WORD_SEP
    else:
        corpus_lines = lines

    args.out_dir.mkdir(parents=True, exist_ok=True)
    corpus = args.out_dir / "corpus.txt"
    corpus.write_text("\n".join(corpus_lines) + "\n", encoding="utf-8")
    counts = collections.Counter(w for l in lines for w in l.split())
    if args.unit == "word":
        (args.out_dir / "unigrams.txt").write_text(
            "\n".join(w for w, _ in counts.most_common()) + "\n", encoding="utf-8"
        )

    arpa = args.out_dir / f"lm.{args.order}gram.arpa"
    binary = args.out_dir / f"lm.{args.order}gram.bin"
    lmplz = find_tool("lmplz", args.kenlm_bin)
    build_binary = find_tool("build_binary", args.kenlm_bin)
    # --discount_fallback: our corpus is small, so some count-of-counts are zero.
    with corpus.open("rb") as src, arpa.open("wb") as dst:
        subprocess.run(
            [lmplz, "-o", str(args.order), "--discount_fallback", "-S", args.memory,
             "-T", str(args.out_dir)],
            stdin=src, stdout=dst, check=True,
        )
    subprocess.run([build_binary, str(arpa), str(binary)], check=True)
    info.update(words=sum(counts.values()), distinct_words=len(counts))
    (args.out_dir / "lm_info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False),
                                               encoding="utf-8")

    print(f"\n{args.unit} LM, order {args.order}, mode {args.mode}: {len(lines)} lines, "
          f"{sum(counts.values())} words, {len(counts)} distinct words")
    print(f"LM: {binary}")


if __name__ == "__main__":
    main()
