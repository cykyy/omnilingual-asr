"""Small neural LM over the model's output units, for n-best rescoring.

A 2-layer LSTM that reads text one model unit (letter or sign) at a time, with
the space as a unit, so it can score words it has never seen, like the token
n-gram, but with a much longer memory.

Training text: training transcripts only. The validation transcripts are used
only to decide when to stop (lowest validation perplexity), never as training
data; the test split is never read.

    python scripts/lm/nlm.py \
        --train-text dataset/regspeech12/data_manifest/train.wrd \
        --valid-text dataset/regspeech12/data_manifest/valid.wrd \
        --labels lm_work/logits/labels.json \
        --out-dir lm_work/nlm

GPU is used if available; on CPU it takes longer (tens of minutes) but works.
rescore_nbest.py loads the result with NeuralLM(<out-dir>).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lm_metrics import make_unit_splitter, strict  # noqa: E402

PAD, BOS, EOS, UNK = "<pad>", "<s>", "</s>", "<unk>"


class LSTMLM(nn.Module):
    def __init__(self, vocab: int, emb: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=0)
        self.rnn = nn.LSTM(emb, hidden, layers, batch_first=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, vocab)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.rnn(self.drop(self.emb(x)))
        return self.out(self.drop(h))


def encode(text: str, split_units, index: dict[str, int]) -> list[int]:
    unk = index[UNK]
    return [index[BOS]] + [index.get(u, unk) for u in split_units(strict(text))] + [index[EOS]]


def batches(seqs: list[list[int]], max_tokens: int, shuffle: bool, rng: random.Random):
    """Length-sorted batches of at most ~max_tokens units each."""
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    groups, cur, cur_len = [], [], 0
    for i in order:
        n = len(seqs[i])
        if cur and max(cur_len, n) * (len(cur) + 1) > max_tokens:
            groups.append(cur)
            cur, cur_len = [], 0
        cur.append(i)
        cur_len = max(cur_len, n)
    if cur:
        groups.append(cur)
    if shuffle:
        rng.shuffle(groups)
    for g in groups:
        width = max(len(seqs[i]) for i in g)
        x = torch.zeros((len(g), width), dtype=torch.long)
        for row, i in enumerate(g):
            x[row, : len(seqs[i])] = torch.tensor(seqs[i])
        yield g, x


def sequence_logprobs(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Sum of natural-log probabilities of each row (padding ignored)."""
    logits = model(x[:, :-1])
    lp = torch.log_softmax(logits.float(), dim=-1)
    tgt = x[:, 1:]
    tok = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    return (tok * (tgt != 0)).sum(-1)


class NeuralLM:
    """Load a trained model and score texts (natural-log probability, with </s>)."""

    def __init__(self, model_dir: Path, device: str | None = None):
        model_dir = Path(model_dir)
        info = json.loads((model_dir / "nlm_info.json").read_text(encoding="utf-8"))
        self.vocab = info["vocab"]
        self.index = {u: i for i, u in enumerate(self.vocab)}
        self.split_units = make_unit_splitter(info["labels"])
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = LSTMLM(len(self.vocab), **info["arch"]).to(self.device)
        self.model.load_state_dict(torch.load(model_dir / "nlm.pt", map_location=self.device))
        self.model.eval()

    @torch.no_grad()
    def score(self, texts: list[str], max_tokens: int = 20000) -> list[float]:
        seqs = [encode(t, self.split_units, self.index) for t in texts]
        out = [0.0] * len(seqs)
        for g, x in batches(seqs, max_tokens, shuffle=False, rng=random.Random(0)):
            for i, s in zip(g, sequence_logprobs(self.model, x.to(self.device)).tolist()):
                out[i] = s
        return out


def evaluate(model, seqs, device, max_tokens) -> float:
    """Per-unit perplexity."""
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for _, x in batches(seqs, max_tokens, shuffle=False, rng=random.Random(0)):
            x = x.to(device)
            total -= sequence_logprobs(model, x).sum().item()
            count += int((x[:, 1:] != 0).sum())
    model.train()
    return math.exp(total / max(count, 1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-text", type=Path, required=True)
    p.add_argument("--valid-text", type=Path, required=True, help="used only to choose when to stop")
    p.add_argument("--labels", type=Path, required=True, help="labels.json from dump_logits.py")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--emb", type=int, default=256)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=3, help="stop after this many epochs without improvement")
    p.add_argument("--max-tokens", type=int, default=16000, help="units per batch")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    if any(s in args.train_text.name for s in ("valid", "test", "dev")):
        raise SystemExit(f"Refusing {args.train_text}: training text must not come from valid or test.")
    if "test" in args.valid_text.name:
        raise SystemExit("Use the validation split, never test, to choose when to stop.")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    labels = json.loads(args.labels.read_text(encoding="utf-8"))["labels"]
    split_units = make_unit_splitter(labels)
    vocab = [PAD, BOS, EOS, UNK] + [l for l in labels if l != ""]
    index = {u: i for i, u in enumerate(vocab)}

    def read(path: Path) -> list[list[int]]:
        lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        return [encode(l, split_units, index) for l in lines]

    train, valid = read(args.train_text), read(args.valid_text)
    unk_rate = sum(s.count(index[UNK]) for s in train) / max(sum(len(s) for s in train), 1)
    print(f"{len(train)} train / {len(valid)} valid sentences, vocab {len(vocab)}, "
          f"train units not in labels: {100 * unk_rate:.3f}%")

    device = torch.device(args.device)
    arch = {"emb": args.emb, "hidden": args.hidden, "layers": args.layers, "dropout": args.dropout}
    model = LSTMLM(len(vocab), **arch).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=0)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    best, bad = float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        for _, x in batches(train, args.max_tokens, shuffle=True, rng=rng):
            x = x.to(device)
            n = int((x[:, 1:] != 0).sum())
            loss = -sequence_logprobs(model, x).sum() / max(n, 1)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        ppl = evaluate(model, valid, device, args.max_tokens)
        sched.step(ppl)
        print(f"epoch {epoch}: valid perplexity {ppl:.3f} ({time.time() - t0:.0f}s)")
        if ppl < best:
            best, bad = ppl, 0
            torch.save(model.state_dict(), args.out_dir / "nlm.pt")
        else:
            bad += 1
            if bad >= args.patience:
                break
    (args.out_dir / "nlm_info.json").write_text(json.dumps({
        "vocab": vocab, "labels": labels, "arch": arch, "valid_perplexity": best,
        "train_text": str(args.train_text), "train_sentences": len(train),
        "params": sum(p.numel() for p in model.parameters()),
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Best valid perplexity {best:.3f}; saved {args.out_dir / 'nlm.pt'}")


if __name__ == "__main__":
    main()
