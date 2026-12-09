"""Zero-shot transcription of a RegSpeech12 split with any Omnilingual ASR model card.

Uses the package's own ASRInferencePipeline (resample, mono, normalise, then the model).
LLM models are told the language (--lang ben_Beng); CTC models ignore it.

Writes a TSV with id and hyp columns, one row per clip, flushed as it goes; an existing
file is resumed.

    python scripts/compare/transcribe_omni.py --model-card omniASR_CTC_7B_v2 \
        --out compare/omni_ctc_7b_v2.tsv
    python scripts/compare/transcribe_omni.py --model-card omniASR_LLM_7B_v2 --lang ben_Beng \
        --out compare/omni_llm_7b_v2.tsv --batch-size 2
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path


def read_split(manifest_dir: Path, split: str) -> list[tuple[str, str]]:
    lines = (manifest_dir / f"{split}.tsv").read_text(encoding="utf-8").splitlines()
    root = Path(lines[0].strip())
    return [(Path(l.split("\t")[0]).stem, str(root / l.split("\t")[0])) for l in lines[1:] if l.strip()]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-card", required=True)
    p.add_argument("--lang", default=None, help="language code for LLM models, e.g. ben_Beng")
    p.add_argument("--manifest-dir", type=Path, default=Path("dataset/regspeech12/data_manifest"))
    p.add_argument("--split", default="test")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--chunk", type=int, default=32, help="clips per write")
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

    items = read_split(args.manifest_dir, args.split)[: args.limit]
    done = set()
    if args.out.exists():
        with args.out.open(encoding="utf-8") as fh:
            done = {r["id"] for r in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)}
    todo = [it for it in items if it[0] not in done]
    print(f"{args.model_card}: {len(items)} clips, {len(done)} already done, {len(todo)} to do")
    if not todo:
        return
    pipeline = ASRInferencePipeline(model_card=args.model_card)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not args.out.exists()
    t0 = time.time()
    with args.out.open("a", encoding="utf-8") as fh:
        if new_file:
            fh.write("id\thyp\n")
        for start in range(0, len(todo), args.chunk):
            batch = todo[start : start + args.chunk]
            hyps = pipeline.transcribe([path for _, path in batch],
                                       lang=[args.lang] * len(batch) if args.lang else None,
                                       batch_size=args.batch_size)
            for (cid, _), h in zip(batch, hyps):
                fh.write(f"{cid}\t{' '.join(h.split())}\n")
            fh.flush()
            print(f"  {start + len(batch)}/{len(todo)} clips, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
