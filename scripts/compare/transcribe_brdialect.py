"""Transcribe a RegSpeech12 split with BanglaTalk's BRDialect model, as its authors publish it.

BRDialect (huggingface.co/Jakir057/BRDialect, Apache-2.0) is ai4bharat/indicwav2vec_v1_bengali
with fine-tuned weights, plus a 5-gram KenLM. Loading and decoding follow the model card:
the base processor and model, the fine-tuned state dict, a pyctcdecode decoder built from the
tokenizer vocabulary sorted by id, beam width 256, pyctcdecode's default LM weights.

The base model is gated on Hugging Face: accept its terms with an account, then give that
account's read token in HF_TOKEN.

Writes a TSV with id, greedy (argmax, no LM) and lm (beam 256 + their 5-gram) columns, one
row per clip, flushed as it goes; an existing file is resumed.

Caveat for any comparison: BRDialect and its 5-gram were trained on Ben-10, which may share
recordings (and transcripts) with RegSpeech12's test split, so its scores here may be
optimistic.

    python scripts/compare/transcribe_brdialect.py \
        --manifest-dir dataset/regspeech12/data_manifest --split test --out compare/brdialect.tsv
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

REPO = "Jakir057/BRDialect"
BASE = "ai4bharat/indicwav2vec_v1_bengali"


def read_split(manifest_dir: Path, split: str) -> list[tuple[str, Path]]:
    lines = (manifest_dir / f"{split}.tsv").read_text(encoding="utf-8").splitlines()
    root = Path(lines[0].strip())
    return [(Path(l.split("\t")[0]).stem, root / l.split("\t")[0]) for l in lines[1:] if l.strip()]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest-dir", type=Path, default=Path("dataset/regspeech12/data_manifest"))
    p.add_argument("--split", default="test")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--beam-width", type=int, default=256)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 1))
    args = p.parse_args()

    from huggingface_hub import hf_hub_download
    from pyctcdecode import build_ctcdecoder
    from transformers import AutoModelForCTC, AutoProcessor

    items = read_split(args.manifest_dir, args.split)[: args.limit]
    done = set()
    if args.out.exists():
        with args.out.open(encoding="utf-8") as fh:
            done = {r["id"] for r in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)}
    todo = [it for it in items if it[0] not in done]
    print(f"{len(items)} clips, {len(done)} already done, {len(todo)} to do")
    if not todo:
        return

    kenlm_path = hf_hub_download(repo_id=REPO, filename="BRDialect/5gram_kenlm.arpa")
    state_path = hf_hub_download(repo_id=REPO, filename="BRDialect/wav2vec2_bangla_regional_dialect.pth")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoProcessor.from_pretrained(BASE)
    model = AutoModelForCTC.from_pretrained(BASE)
    model.load_state_dict(torch.load(state_path, map_location="cpu")["model"])
    model.to(device).eval()
    vocab = processor.tokenizer.get_vocab()
    labels = [k for k, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
    decoder = build_ctcdecoder(labels, str(kenlm_path))
    print(f"Loaded BRDialect on {device}; vocabulary {len(labels)}; LM {kenlm_path}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not args.out.exists()
    t0 = time.time()
    chunk = 64
    with args.out.open("a", encoding="utf-8") as fh, mp.get_context("fork").Pool(args.workers) as pool:
        if new_file:
            fh.write("id\tgreedy\tlm\n")
        for start in range(0, len(todo), chunk):
            batch = todo[start : start + chunk]
            logits_list, greedy = [], []
            for cid, path in batch:
                wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
                wav = wav.mean(axis=1)
                if sr != 16_000:
                    raise SystemExit(f"{path}: expected 16 kHz, got {sr}")
                inputs = processor(wav, sampling_rate=16_000, return_tensors="pt", padding=False)
                with torch.no_grad():
                    logits = model(inputs.input_values.to(device)).logits[0].float().cpu()
                # The tokenizer, not the processor: a processor with an LM would beam-search here.
                greedy.append(processor.tokenizer.batch_decode(logits.argmax(-1).unsqueeze(0))[0])
                logits_list.append(logits.numpy().astype(np.float32))
            lm = decoder.decode_batch(pool, logits_list, beam_width=args.beam_width)
            for (cid, _), g, l in zip(batch, greedy, lm):
                fh.write(f"{cid}\t{' '.join(g.split())}\t{' '.join(l.split())}\n")
            fh.flush()
            print(f"  {start + len(batch)}/{len(todo)} clips, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
