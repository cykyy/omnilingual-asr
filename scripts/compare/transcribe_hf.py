"""Zero-shot transcription of a RegSpeech12 split with Whisper or MMS (Hugging Face Transformers).

* whisper: openai/whisper-large-v3, language set to Bengali, task "transcribe", decoded with the
  Transformers pipeline default (beam search, 5 beams; Whisper's generation config sets no
  temperature fallback). Clips longer than 30 s are transcribed in 30 s chunks by the pipeline.
* mms:     facebook/mms-1b-all with its Bengali adapter ("ben"), greedy CTC decoding.

Writes a TSV with id and hyp columns, one row per clip, flushed as it goes; an existing file
is resumed.

    python scripts/compare/transcribe_hf.py --system whisper --out compare/whisper_large_v3.tsv
    python scripts/compare/transcribe_hf.py --system mms --out compare/mms_1b_all.tsv
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

MODELS = {"whisper": "openai/whisper-large-v3", "mms": "facebook/mms-1b-all"}


def read_split(manifest_dir: Path, split: str) -> list[tuple[str, Path]]:
    lines = (manifest_dir / f"{split}.tsv").read_text(encoding="utf-8").splitlines()
    root = Path(lines[0].strip())
    return [(Path(l.split("\t")[0]).stem, root / l.split("\t")[0]) for l in lines[1:] if l.strip()]


def load_audio(path: Path) -> np.ndarray:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != 16_000:
        raise SystemExit(f"{path}: expected 16 kHz, got {sr}")
    return wav.mean(axis=1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--system", choices=sorted(MODELS), required=True)
    p.add_argument("--manifest-dir", type=Path, default=Path("dataset/regspeech12/data_manifest"))
    p.add_argument("--split", default="test")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=8, help="Whisper only")
    p.add_argument("--chunk", type=int, default=32, help="clips per write")
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    items = read_split(args.manifest_dir, args.split)[: args.limit]
    done = set()
    if args.out.exists():
        with args.out.open(encoding="utf-8") as fh:
            done = {r["id"] for r in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)}
    todo = [it for it in items if it[0] not in done]
    print(f"{MODELS[args.system]}: {len(items)} clips, {len(done)} already done, {len(todo)} to do")
    if not todo:
        return

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if args.system == "whisper":
        from transformers import pipeline

        asr = pipeline("automatic-speech-recognition", model=MODELS["whisper"], device=device,
                       dtype=torch.float16 if device != "cpu" else torch.float32, chunk_length_s=30)
        # Decoding is the pipeline default (beam search, 5 beams); only language and task are set.
        gen = {"language": "bengali", "task": "transcribe"}

        def run(items, batch_size):
            out = asr([{"raw": load_audio(path), "sampling_rate": 16_000} for _, path in items],
                      batch_size=batch_size, generate_kwargs=gen)
            return [o["text"] for o in out]

        def transcribe(batch):
            try:
                return run(batch, args.batch_size)
            except torch.OutOfMemoryError:
                # Same decoding, one clip at a time, if a batch does not fit in GPU memory.
                torch.cuda.empty_cache()
                print("  GPU memory full: this group runs one clip at a time")
                return [run([item], 1)[0] for item in batch]
    else:
        from transformers import AutoProcessor, Wav2Vec2ForCTC

        processor = AutoProcessor.from_pretrained(MODELS["mms"], target_lang="ben")
        model = Wav2Vec2ForCTC.from_pretrained(MODELS["mms"], target_lang="ben", ignore_mismatched_sizes=True)
        model.to(device).eval()

        def transcribe(batch):
            hyps = []
            for _, path in batch:
                inputs = processor(load_audio(path), sampling_rate=16_000, return_tensors="pt")
                with torch.no_grad():
                    logits = model(inputs.input_values.to(device)).logits[0]
                hyps.append(processor.decode(logits.argmax(-1).cpu()))
            return hyps
    print(f"Loaded {MODELS[args.system]} on {device}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not args.out.exists()
    t0 = time.time()
    with args.out.open("a", encoding="utf-8") as fh:
        if new_file:
            fh.write("id\thyp\n")
        for start in range(0, len(todo), args.chunk):
            batch = todo[start : start + args.chunk]
            for (cid, _), h in zip(batch, transcribe(batch)):
                fh.write(f"{cid}\t{' '.join(h.split())}\n")
            fh.flush()
            print(f"  {start + len(batch)}/{len(todo)} clips, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
