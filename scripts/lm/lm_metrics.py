"""Scoring helpers shared by the n-gram LM decoding scripts.

Strict WER matches the thesis: words are split on whitespace and nothing else
is normalized. The normalized variant replaces every Unicode punctuation (P*)
or symbol (S*) character with a space. Bangla vowel signs and hasanta are
marks (M*), so they are kept.
"""

from __future__ import annotations

import random
import re
import unicodedata
from typing import Callable, Dict, List, Sequence, Tuple


def edit_distance(a: Sequence, b: Sequence) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def strict(text: str) -> str:
    return " ".join(text.split())


TAG = re.compile(r"^<[^<>]*>$")  # transcription markers such as "<>" in RegSpeech12


def no_tags(text: str) -> str:
    """Strict text without marker tokens like "<>" (punctuation kept)."""
    return " ".join(w for w in text.split() if not TAG.match(w))


def no_punct(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in text)
    return " ".join(text.split())


def make_unit_splitter(labels: Sequence[str]) -> Callable[[str], List[str]]:
    """Split text into the model's output units (longest match over labels).

    A space is one unit, as the tokenizer's word-boundary token is. Characters
    that are not in `labels` count as one unit each.
    """
    units = sorted({l for l in labels if l and l != " "}, key=len, reverse=True)
    max_len = max((len(u) for u in units), default=1)
    unit_set = set(units)

    def split(text: str) -> List[str]:
        text = strict(text)
        out, i = [], 0
        while i < len(text):
            if text[i] == " ":
                out.append(" ")
                i += 1
                continue
            for n in range(min(max_len, len(text) - i), 0, -1):
                if text[i : i + n] in unit_set or n == 1:
                    out.append(text[i : i + n])
                    i += n
                    break
        return out

    return split


WORD_SEP = "|"  # word boundary in token-level LMs and the lexicon-free decoder


def token_line(text: str, split_units: Callable[[str], List[str]]) -> str:
    """'আমি যাব' -> 'আ ম ি | য া ব': model units, WORD_SEP between words."""
    return " ".join(WORD_SEP if u == " " else u for u in split_units(text))


def edit_ops(a: Sequence, b: Sequence) -> Tuple[int, int, int]:
    """(substitutions, deletions, insertions) turning reference a into hypothesis b.

    Same total cost as edit_distance; among equal-cost alignments it prefers
    substitutions, then deletions.
    """
    m = len(b)
    prev = [(j, 0, 0, j) for j in range(m + 1)]  # (cost, subs, dels, ins)
    for i in range(1, len(a) + 1):
        cur = [(i, 0, i, 0)] + [None] * m
        for j in range(1, m + 1):
            same = a[i - 1] == b[j - 1]
            c, s, d, ins = prev[j - 1]
            best = (c + (not same), s + (not same), d, ins)
            c, s, d, ins = prev[j]
            if c + 1 < best[0]:
                best = (c + 1, s, d + 1, ins)
            c, s, d, ins = cur[j - 1]
            if c + 1 < best[0]:
                best = (c + 1, s, d, ins + 1)
            cur[j] = best
        prev = cur
    _, s, d, ins = prev[m]
    return s, d, ins


def align(ref: list[str], hyp: list[str]) -> list[tuple[str | None, str | None]]:
    """Minimum-edit alignment as (ref word or None, hyp word or None) pairs."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]), d[i - 1][j] + 1, d[i][j - 1] + 1)
    pairs, i, j = [], n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            pairs.append((ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            pairs.append((ref[i - 1], None))
            i -= 1
        else:
            pairs.append((None, hyp[j - 1]))
            j -= 1
    return pairs[::-1]


def correct_ref_words(ref: list[str], hyp: list[str]) -> list[bool]:
    """For each reference word: did the hypothesis get it right (aligned to an equal word)?"""
    return [r == h for r, h in align(ref, hyp) if r is not None]


def repair_damage(ref: str, base: str, new: str) -> Tuple[int, int]:
    """(repaired, damaged) reference words going from `base` to `new`.

    Repaired: wrong in base, right in new. Damaged: right in base, wrong in new.
    """
    d = repair_damage_insert(ref, base, new)
    return d["repaired"], d["damaged"]


def repair_damage_insert(ref: str, base: str, new: str) -> Dict[str, int]:
    """Splits the change in word errors from `base` to `new` into three parts.

    Word errors = reference words not matched + inserted words (one alignment), so
    errors(new) - errors(base) = damaged - repaired + (inserted_new - inserted_base)
    exactly, as in the repair/damage analysis of arXiv 2610.30385.
    """
    r = strict(ref).split()
    out = {}
    for tag, hyp in (("base", base), ("new", new)):
        pairs = align(r, strict(hyp).split())
        out[f"correct_{tag}"] = [a == b for a, b in pairs if a is not None]
        out[f"ins_{tag}"] = sum(a is None for a, _ in pairs)
    b, n = out["correct_base"], out["correct_new"]
    rep = sum((not x) and y for x, y in zip(b, n))
    dam = sum(x and (not y) for x, y in zip(b, n))
    return {"repaired": rep, "damaged": dam, "ins_base": out["ins_base"], "ins_new": out["ins_new"],
            "errors_base": b.count(False) + out["ins_base"], "errors_new": n.count(False) + out["ins_new"]}


def utterance_errors(
    ref: str, hyp: str, split_units: Callable[[str], List[str]]
) -> Dict[str, int]:
    """Per-utterance error counts and reference lengths for every metric."""
    r, h = strict(ref), strict(hyp)
    rn, hn = no_punct(ref), no_punct(hyp)
    s, d, i = edit_ops(r.split(), h.split())
    rt, ht = no_tags(r), no_tags(h)
    return {
        "wer_e": s + d + i,
        "wer_n": len(r.split()),
        "twer_e": edit_distance(rt.split(), ht.split()),
        "twer_n": len(rt.split()),
        "sub_e": s,
        "del_e": d,
        "ins_e": i,
        "nwer_e": edit_distance(rn.split(), hn.split()),
        "nwer_n": len(rn.split()),
        "uer_e": edit_distance(split_units(r), split_units(h)),
        "uer_n": len(split_units(r)),
        "cer_e": edit_distance(list(r), list(h)),
        "cer_n": len(r),
    }


METRICS = (("wer", "WER"), ("twer", "WER (no <> tag)"), ("nwer", "WER (no punct)"),
           ("uer", "UER"), ("cer", "CER"))


def summarize(rows: List[Dict[str, int]]) -> Dict[str, float]:
    out = {}
    for key, _ in METRICS:
        e = sum(r[f"{key}_e"] for r in rows)
        n = sum(r[f"{key}_n"] for r in rows)
        out[key] = 100.0 * e / max(n, 1)
    # Word substitution / deletion / insertion rates; they add up to WER.
    n = sum(r["wer_n"] for r in rows) or 1
    for key in ("sub", "del", "ins"):
        if rows and all(f"{key}_e" in r for r in rows):
            out[key] = 100.0 * sum(r[f"{key}_e"] for r in rows) / n
    return out


def paired_bootstrap(
    base: List[Dict[str, int]],
    new: List[Dict[str, int]],
    key: str = "wer",
    n_resamples: int = 1000,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Mean change in `key` (new minus base, in points) with a 95% interval."""
    rng = random.Random(seed)
    idx = range(len(base))
    deltas = []
    for _ in range(n_resamples):
        sample = [rng.choice(idx) for _ in idx]
        n = sum(base[i][f"{key}_n"] for i in sample) or 1
        eb = sum(base[i][f"{key}_e"] for i in sample)
        en = sum(new[i][f"{key}_e"] for i in sample)
        deltas.append(100.0 * (en - eb) / n)
    deltas.sort()
    return (
        sum(deltas) / len(deltas),
        deltas[int(0.025 * n_resamples)],
        deltas[int(0.975 * n_resamples) - 1],
    )


def format_table(results: Dict[str, Dict[str, float]]) -> str:
    head = f"{'system':34s}" + "".join(f"{name:>16s}" for _, name in METRICS)
    lines = [head, "-" * len(head)]
    for system, m in results.items():
        lines.append(f"{system:34s}" + "".join(f"{m[k]:15.2f}%" for k, _ in METRICS))
    return "\n".join(lines)
