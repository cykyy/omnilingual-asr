"""Step 5 (optional, paid API): LLM correction of the rescored n-best lists.

An LLM reads each clip's top hypotheses (best first, from rescore_nbest.py) and
writes the transcript it thinks is right, keeping the dialect's own spelling.
This is generative error correction (GER) on top of the CTC model; the audio is
never sent. Several LLMs can be compared under the same protocol.

Protocol (same rule as every other step: choose on validation, test once):

1. Every model x prompt variant is scored on the same --tune-limit validation
   clips and chosen by --tune-metric (default: WER without punctuation and
   without the "<>" marker, so copying transcription conventions from the
   examples cannot decide the choice). Variants: zero-shot, and few-shot with
   --shots examples.
   * The examples are drawn once, from validation clips outside the tuning
     sample, and are the same for every validation and test clip (one set per
     region; one set for all clips with --no-region). So validation measures
     exactly the prompt that test uses.
   * The tuning sample leaves out the clips used in earlier smoke tests
     (--exclude-smoke: the first N clips of the seed-0 sample).
2. The best model x variant is run once on the whole test split. With
   --test-all-models, every model also runs on test with its own best variant
   (each still chosen on validation), so models can be compared on test.
3. Safety net (fixed in advance, not tuned): an empty answer, a refusal, an
   error, or an answer whose word count is outside 0.5x-2x of the top
   hypothesis falls back to the top hypothesis. How often this happened is
   reported.

Diagnostics written to the report, per system (validation and test):
* the change in word errors against the rescored top hypothesis split exactly
  into repaired words, damaged words and the change in inserted words
  (arXiv 2610.30385), and the share of clips that got better / worse;
* words the LLM wrote that appear in none of the shown hypotheses ("new words"):
  how many are only "<>" or punctuation, how many are in the reference, and how
  many are outside the training vocabulary;
* memorisation check: words that are in the reference but in no shown
  hypothesis and not in the training text, per 1,000 reference words. A model
  that memorised the public test set would find many more of these on test
  than on validation.

Models are given as provider:model with --models:
* anthropic:<model>  Claude API (ANTHROPIC_API_KEY or `ant auth login`). Server-side
  refusal fallbacks (another model answering a refused request) are off, so
  every answer comes from the named model; --fallbacks turns them on. Each
  answer records which model served it.
* bedrock:<model>    Claude in Amazon Bedrock (AWS credentials; --aws-region). No
  server-side fallbacks there: a refusal falls back to the top hypothesis.
* openai:<model>     OpenAI Responses API (OPENAI_API_KEY).
* mock:<name>        no API; answers with the top hypothesis (for the selftest).

Every answer is saved to <out-dir>/responses.jsonl as it arrives, so an
interrupted run resumes without paying twice. Run with --dry-run first to see
a prompt without calling any API.

    python scripts/lm/llm_correct.py \
        --rescored-dir lm_work/rescore \
        --train-text dataset/regspeech12/data_manifest/train.wrd \
        --models anthropic:claude-opus-5-5 openai:gpt-6.2-astra \
        --out-dir lm_work/llm
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lm_metrics import (  # noqa: E402
    METRICS,
    format_table,
    make_unit_splitter,
    no_punct,
    paired_bootstrap,
    repair_damage_insert,
    strict,
    summarize,
    utterance_errors,
)

DEFAULT_MODELS = ["anthropic:claude-opus-5-5", "openai:gpt-6.2-astra"]
# List prices, US$ per million tokens, on the vendors' own APIs (checked 6 Dec 2026).
# Bedrock prices differ; the report labels the estimate accordingly.
PRICES = {
    "claude-opus-5-5": {"input": 4.00, "output": 20.00, "cache_read": 0.20, "cache_write": 5.00},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_read": 0.10, "cache_write": 2.50},
    "gpt-6.2-astra": {"input": 8.00, "output": 40.00, "cache_read": 0.40, "cache_write": 10.00},
    "gpt-6.2-sol": {"input": 2.00, "output": 10.00, "cache_read": 0.10, "cache_write": 2.50},
}

SYSTEM_PROMPT = """You correct the output of a speech recogniser for spontaneous Bangladeshi regional Bangla.

For one audio clip you get the recogniser's best candidate transcripts, best first, and the region the speaker is from. Write the transcript of what was most likely said.

How the reference transcripts are written:
- In the speaker's own dialect, as it sounds. Dialect words and dialect spellings are correct; do not change them into standard Bangla.
- Bangla script, with the same kind of punctuation the candidates use.

How to decide:
- The candidates come from the same audio, so the right words are usually among them. Prefer words that appear in the candidates.
- Fix a word only when another candidate, or the sentence around it, makes the fix clearly more likely. When unsure, keep the first candidate's word.
- Do not translate, explain, add or remove content, or merge sentences.

Reply with JSON only: {"transcript": "<the transcript>"}"""

SCHEMA = {
    "type": "object",
    "properties": {"transcript": {"type": "string"}},
    "required": ["transcript"],
    "additionalProperties": False,
}


def load_rescored(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


NO_REGION = False  # set by --no-region: no region line, examples from random regions


def system_prompt() -> str:
    if NO_REGION:
        return SYSTEM_PROMPT.replace(", best first, and the region the speaker is from.", ", best first.")
    return SYSTEM_PROMPT


def candidates_block(clip: dict, n: int) -> str:
    lines = ([] if NO_REGION else [f"Region: {clip['region']}"]) + ["Candidates (best first):"]
    lines += [f"{i}. {h}" for i, h in enumerate(clip["hyps"][:n], 1)]
    return "\n".join(lines)


def examples_text(examples: list[dict], n: int) -> str:
    head = ("Examples from other clips, with the correct transcript:" if NO_REGION
            else "Examples from other clips of this region, with the correct transcript:")
    parts = [head]
    for ex in examples:
        parts.append(candidates_block(ex, n) + f"\nCorrect transcript: {strict(ex['ref'])}")
    return "\n\n".join(parts)


def example_key(clip: dict) -> str:
    return "all" if NO_REGION else clip["region"]


def fixed_examples(candidates: list[dict], k: int, seed: int) -> dict[str, list[dict]]:
    """Draw the few-shot examples once: one set per region (or one set for all clips with
    --no-region). `candidates` must exclude the tuning sample, so no clip is ever its own
    example and validation and test see exactly the same prompt."""
    groups: dict[str, list[dict]] = collections.defaultdict(list)
    for c in sorted(candidates, key=lambda c: c["id"]):
        groups[example_key(c)].append(c)
    out = {}
    for key, cs in sorted(groups.items()):
        if len(cs) < k:
            raise SystemExit(f"Only {len(cs)} example candidates for '{key}', need {k}; lower --tune-limit or --shots.")
        out[key] = random.Random(f"{seed}-examples-{key}").sample(cs, k)
    return out


def build_prompt(clip: dict, shots: int, examples: dict[str, list[dict]], args) -> tuple[list[str], str]:
    """(system text blocks, user text). The system blocks are the cacheable prefix."""
    system = [system_prompt()]
    if shots:
        system.append(examples_text(examples[example_key(clip)][:shots], args.show))
    return system, candidates_block(clip, args.show)


class Caller:
    """One provider:model. __call__ returns {text, stop_reason, model, usage}."""

    def __init__(self, spec: str, args):
        self.spec = spec
        self.provider, _, self.model = spec.partition(":")
        self.price = PRICES.get(self.model.removeprefix("anthropic."))
        try:
            self._make_client(args)
        except Exception as e:  # e.g. no API key in the environment
            raise SystemExit(f"Cannot set up {spec}: {type(e).__name__}: {e}")
        self.effort = args.effort
        self.fallbacks = args.fallbacks

    def _make_client(self, args) -> None:
        if self.provider == "anthropic":
            import anthropic

            self.client = anthropic.Anthropic(max_retries=6)
        elif self.provider == "bedrock":
            import anthropic

            self.client = anthropic.AnthropicBedrockMantle(aws_region=args.aws_region, max_retries=6)
            if not self.model.startswith("anthropic."):
                self.model = f"anthropic.{self.model}"
        elif self.provider == "openai":
            import openai

            self.client = openai.OpenAI(max_retries=6)
        elif self.provider == "mock":
            self.client = None
        else:
            raise SystemExit(f"Unknown provider in '{self.spec}'; use anthropic:, bedrock:, openai: or mock:")

    def __call__(self, system: list[str], user: str, clip: dict, cache_key: str) -> dict:
        if self.provider == "mock":
            return {"text": json.dumps({"transcript": clip["hyps"][0]}, ensure_ascii=False),
                    "stop_reason": "end_turn", "model": self.model, "usage": {}}
        if self.provider == "openai":
            return self._openai(system, user, cache_key)
        return self._claude(system, user)

    def _claude(self, system: list[str], user: str) -> dict:
        blocks = [{"type": "text", "text": t} for t in system]
        blocks[-1]["cache_control"] = {"type": "ephemeral"}  # cache the per-region prefix
        common = dict(model=self.model, max_tokens=16000, system=blocks,
                      messages=[{"role": "user", "content": user}],
                      output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": SCHEMA}})
        if self.provider == "anthropic" and self.fallbacks:
            resp = self.client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **common)
        else:
            resp = self.client.messages.create(**common)
        u = resp.usage
        cache_read = getattr(u, "cache_read_input_tokens", 0) or 0
        cache_write = getattr(u, "cache_creation_input_tokens", 0) or 0
        return {
            "text": next((b.text for b in resp.content if b.type == "text"), ""),
            "stop_reason": "refusal" if resp.stop_reason == "refusal" else resp.stop_reason,
            "model": resp.model,
            # Anthropic input_tokens already excludes cache reads and writes.
            "usage": {"input": u.input_tokens, "output": u.output_tokens,
                      "cache_read": cache_read, "cache_write": cache_write},
        }

    def _openai(self, system: list[str], user: str, cache_key: str) -> dict:
        resp = self.client.responses.create(
            model=self.model,
            instructions="\n\n".join(system),  # stable per region: OpenAI caches the prefix
            input=user,
            reasoning={"effort": self.effort},
            text={"format": {"type": "json_schema", "name": "transcript", "strict": True, "schema": SCHEMA}},
            max_output_tokens=16000,
            prompt_cache_key=cache_key,
        )
        text, refused = "", False
        for item in resp.output:
            if item.type != "message":
                continue
            for part in item.content:
                if part.type == "refusal":
                    refused = True
                elif part.type == "output_text":
                    text += part.text
        u = resp.usage
        d = u.input_tokens_details
        cache_read = getattr(d, "cached_tokens", 0) or 0
        cache_write = getattr(d, "cache_write_tokens", 0) or 0
        return {
            "text": text,
            "stop_reason": "refusal" if refused else (resp.status or "completed"),
            "model": resp.model,
            # OpenAI input_tokens includes cached tokens; keep only the uncached part here.
            "usage": {"input": max(u.input_tokens - cache_read - cache_write, 0), "output": u.output_tokens,
                      "cache_read": cache_read, "cache_write": cache_write},
        }


def parse_answer(raw: dict, clip: dict) -> tuple[str, str]:
    """(final transcript, status). Falls back to the top hypothesis when unusable."""
    top = clip["hyps"][0]
    if raw.get("error"):
        return top, "error"
    if raw.get("stop_reason") == "refusal":
        return top, "refusal"
    try:
        text = strict(json.loads(raw["text"])["transcript"])
    except (json.JSONDecodeError, KeyError, TypeError):
        return top, "unparsable"
    n_top, n = max(len(top.split()), 1), len(text.split())
    if not text or not (0.5 <= n / n_top <= 2.0):
        return top, "length_guard"
    return text, "ok"


class FatalAPIError(Exception):
    pass


def is_fatal(e: Exception) -> bool:
    """Errors that will repeat on every call: authentication, permission, unknown model."""
    if getattr(e, "status_code", None) in (401, 403, 404):
        return True
    msg = str(e).lower()
    return isinstance(e, TypeError) and ("api_key" in msg or "authentication" in msg or "auth_token" in msg)


class Store:
    """responses.jsonl, one line per (system name, split, clip id); resumable."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.data: dict[tuple, dict] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                self.data[(r["system"], r["split"], r["id"])] = r

    def get(self, key):
        return self.data.get(key)

    def done(self, key) -> bool:
        """Saved and usable. Clips saved with an error are called again on the next run."""
        rec = self.data.get(key)
        return rec is not None and not rec.get("error")

    def put(self, key, raw: dict) -> None:
        rec = {"system": key[0], "split": key[1], "id": key[2], **raw}
        with self.lock:
            self.data[key] = rec
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_system(clips, split, system: dict, examples, store, args) -> list[dict]:
    caller, shots, name = system["caller"], system["shots"], system["name"]
    todo = [c for c in clips if not store.done((name, split, c["id"]))]
    if todo:
        print(f"  {name} on {split}: {len(todo)} calls ({len(clips) - len(todo)} saved)")

    def work(c):
        key = (name, split, c["id"])
        sys_blocks, user = build_prompt(c, shots, examples, args)
        try:
            raw = caller(sys_blocks, user, c, cache_key=f"ger-{shots}-{example_key(c)}")
        except Exception as e:
            if is_fatal(e):  # bad key, no access, unknown model: every call would fail the same way
                raise FatalAPIError(f"{name}: {type(e).__name__}: {e}") from e
            # Anything else is recorded; the clip falls back to the top hypothesis for now and
            # is called again on the next run.
            raw = {"error": f"{type(e).__name__}: {e}", "stop_reason": None, "model": None, "usage": {}}
        store.put(key, raw)

    done = 0
    ex = ThreadPoolExecutor(max_workers=args.workers)
    try:
        for f in as_completed([ex.submit(work, c) for c in todo]):
            f.result()
            done += 1
            if done % 100 == 0:
                print(f"    {done}/{len(todo)}")
    except FatalAPIError as e:
        ex.shutdown(wait=True, cancel_futures=True)
        raise SystemExit(f"Stopped: {e}\nNothing was saved for the failed calls; fix this and run again.")
    ex.shutdown(wait=True)
    out = []
    for c in clips:
        raw = store.get((name, split, c["id"]))
        text, status = parse_answer(raw, c)
        out.append({"clip": c, "text": text, "status": status, "raw": raw})
    return out


def usage_cost(records: list[dict], price: dict | None) -> dict:
    tot = collections.Counter()
    for r in records:
        tot.update(r.get("usage") or {})
    out = {k: int(tot[k]) for k in ("input", "output", "cache_read", "cache_write")}
    out["usd_at_list_price"] = round(sum(tot[k] * price[k] for k in price) / 1e6, 2) if price else None
    return out


def diagnostics(results, show: int, train_vocab: set[str] | None) -> dict:
    changed = better = worse = 0
    repaired = damaged = ins_delta = ref_words = 0
    new_words = new_tag_punct = new_in_ref = new_oov = unexplained = 0
    for r in results:
        c, text = r["clip"], r["text"]
        shown, ref = c["hyps"][:show], strict(c["ref"])
        top = shown[0]
        changed += text != top
        d = repair_damage_insert(ref, top, text)
        repaired, damaged = repaired + d["repaired"], damaged + d["damaged"]
        ins_delta += d["ins_new"] - d["ins_base"]
        ref_words += len(ref.split())
        better += d["errors_new"] < d["errors_base"]
        worse += d["errors_new"] > d["errors_base"]
        seen = {w for h in shown for w in h.split()}
        ref_set = set(ref.split())
        for w in text.split():
            if w in seen:
                continue
            new_words += 1
            new_tag_punct += no_punct(w) == ""
            new_in_ref += w in ref_set
            if train_vocab is not None:
                new_oov += w not in train_vocab
                # In the reference, in no shown hypothesis, never in the training text:
                # hard to get right without having seen the reference.
                unexplained += w in ref_set and w not in train_vocab and no_punct(w) != ""
    pct = lambda a, b: round(100.0 * a / b, 2) if b else None
    return {
        "clips": len(results), "changed_from_top_hypothesis": changed,
        "status": dict(collections.Counter(r["status"] for r in results)),
        "served_by": {str(k): v for k, v in collections.Counter(r["raw"].get("model") for r in results).items()},
        "repaired_words_pct_of_ref": pct(repaired, ref_words),
        "damaged_words_pct_of_ref": pct(damaged, ref_words),
        "inserted_change_pct_of_ref": pct(ins_delta, ref_words),
        "repaired_words": repaired, "damaged_words": damaged, "inserted_change": ins_delta,
        "clips_better": better, "clips_worse": worse,
        "new_words": new_words, "new_words_only_tag_or_punct": new_tag_punct,
        "new_words_in_reference": new_in_ref,
        "new_words_not_in_train_vocab": new_oov if train_vocab is not None else None,
        "memorisation_check_per_1000_ref_words": (round(1000.0 * unexplained / ref_words, 2)
                                                  if train_vocab is not None and ref_words else None),
    }


def diag_line(name: str, d: dict) -> str:
    return (f"{name[:58]:58s}{d['repaired_words_pct_of_ref']:9.2f}%{d['damaged_words_pct_of_ref']:9.2f}%"
            f"{d['inserted_change_pct_of_ref']:+9.2f}%{d['clips_better']:8d}{d['clips_worse']:7d}")


DIAG_HEAD = (f"{'vs rescored top hypothesis':58s}{'repaired':>10s}{'damaged':>10s}{'ins chg':>10s}"
             f"{'better':>8s}{'worse':>7s}   (% of reference words; clips)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rescored-dir", type=Path, default=Path("lm_work/rescore"))
    p.add_argument("--labels", type=Path, default=Path("lm_work/logits/labels.json"),
                   help="labels.json, for UER (falls back to characters if missing)")
    p.add_argument("--train-text", type=Path, default=None, help="for the new-word vocabulary check")
    p.add_argument("--out-dir", type=Path, default=Path("lm_work/llm"))
    p.add_argument("--tune-split", default="valid")
    p.add_argument("--test-split", default="test")
    p.add_argument("--tune-limit", type=int, default=300, help="validation clips used to compare systems")
    p.add_argument("--shots", type=int, default=5, help="examples in the few-shot variant")
    p.add_argument("--show", type=int, default=5, help="hypotheses shown per clip")
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="provider:model, e.g. openai:gpt-6.2-astra")
    p.add_argument("--test-all-models", action="store_true",
                   help="also run every model on test with its own best variant")
    p.add_argument("--aws-region", default="us-east-1")
    p.add_argument("--effort", choices=["low", "medium", "high"], default="low",
                   help="reasoning effort, the same level for every model")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dry-run", action="store_true", help="print one prompt and stop")
    p.add_argument("--tune-metric", choices=[k for k, _ in METRICS], default="nwer",
                   help="metric used to choose between systems on validation (default: WER without "
                        "punctuation and without the <> marker)")
    p.add_argument("--exclude-smoke", type=int, default=50,
                   help="leave out of the tuning sample the first N clips of the seed-0 sample, which "
                        "earlier smoke tests used (0 = none)")
    p.add_argument("--fallbacks", action="store_true",
                   help="Claude API only: let another model answer if a request is refused (off by default)")
    p.add_argument("--no-region", action="store_true",
                   help="ablation: do not tell the LLM the region; few-shot examples from random regions")
    p.add_argument("--validation-only", action="store_true",
                   help="compare systems on validation and stop before test (smoke test: add --tune-limit 10)")
    args = p.parse_args()
    global NO_REGION
    NO_REGION = args.no_region

    tune = load_rescored(args.rescored_dir / f"rescored_{args.tune_split}.jsonl")
    test = load_rescored(args.rescored_dir / f"rescored_{args.test_split}.jsonl")
    # Tuning sample: validation clips minus those the earlier smoke tests used.
    smoke = ({c["id"] for c in random.Random(0).sample(tune, min(args.exclude_smoke, len(tune)))}
             if args.exclude_smoke else set())
    available = [c for c in tune if c["id"] not in smoke]
    if args.tune_limit and args.tune_limit < len(available):
        tune_sel = random.Random(args.seed).sample(available, args.tune_limit)
    else:
        tune_sel = available
    # Few-shot examples: other validation clips, outside the tuning sample, fixed for every clip.
    in_tuning = {c["id"] for c in tune_sel}
    examples = (fixed_examples([c for c in available if c["id"] not in in_tuning], args.shots, args.seed)
                if args.shots else {})

    if args.dry_run:
        sys_blocks, user = build_prompt(test[0], args.shots, examples, args)
        print("SYSTEM:\n" + "\n---\n".join(sys_blocks) + "\n\nUSER:\n" + user)
        return

    labels = json.loads(args.labels.read_text(encoding="utf-8"))["labels"] if args.labels.exists() else []
    split_units = make_unit_splitter(labels) if labels else (lambda t: list(strict(t)))
    train_vocab = None
    if args.train_text:
        train_vocab = {w for l in args.train_text.read_text(encoding="utf-8").splitlines() for w in l.split()}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    store = Store(args.out_dir / "responses.jsonl")

    systems = []
    for spec in args.models:
        caller = Caller(spec, args)
        for shots in (0, args.shots):
            label = ("zero-shot" if shots == 0
                     else f"{shots}-shot fixed {'mixed-region' if NO_REGION else 'same-region'} examples")
            if NO_REGION:
                label += ", no region given"
            systems.append({"name": f"{spec} | {label}", "spec": spec, "caller": caller, "shots": shots})

    # 1. Every model x variant on the same validation clips.
    tuning = {"rescored top hypothesis": summarize([utterance_errors(c["ref"], c["hyps"][0], split_units)
                                                    for c in tune_sel])}
    tune_diag = {}
    print(f"Comparing {len(systems)} systems on {len(tune_sel)} {args.tune_split} clips "
          f"({len(smoke)} smoke-test clips left out; effort {args.effort}; chosen by {args.tune_metric})")
    for s in systems:
        res = run_system(tune_sel, args.tune_split, s, examples, store, args)
        tuning[s["name"]] = summarize([utterance_errors(r["clip"]["ref"], r["text"], split_units) for r in res])
        tune_diag[s["name"]] = diagnostics(res, args.show, train_vocab)
        print(f"  {s['name']}: WER {tuning[s['name']]['wer']:.2f}%, "
              f"{args.tune_metric} {tuning[s['name']][args.tune_metric]:.2f}%")
    best_per_model = {}
    for s in systems:
        key = args.tune_metric
        if s["spec"] not in best_per_model or tuning[s["name"]][key] < tuning[best_per_model[s["spec"]]["name"]][key]:
            best_per_model[s["spec"]] = s
    chosen = min(best_per_model.values(), key=lambda s: tuning[s["name"]][args.tune_metric])
    print(f"Chosen on {args.tune_split}: {chosen['name']}")
    if args.validation_only:
        print("\n" + format_table(tuning))
        print("\n" + DIAG_HEAD)
        for s in systems:
            print(diag_line(s["name"], tune_diag[s["name"]]) + f"   status {tune_diag[s['name']]['status']}")
        for spec in best_per_model:
            recs = [r for (name, split, _), r in store.data.items()
                    if name.startswith(spec + " |") and split == args.tune_split]
            print(f"  {spec} tokens and cost so far: {usage_cost(recs, best_per_model[spec]['caller'].price)}")
        print("Stopped before test (--validation-only).")
        return

    # 2. Test once: the chosen system (and, with --test-all-models, each model's best variant).
    test_systems = list(best_per_model.values()) if args.test_all_models else [chosen]
    t0 = time.time()
    refs = [c["ref"] for c in test]
    rows = {
        "greedy (thesis setup)": [utterance_errors(r, c["greedy"], split_units) for r, c in zip(refs, test)],
        "rescored top hypothesis": [utterance_errors(r, c["hyps"][0], split_units) for r, c in zip(refs, test)],
    }
    outputs, test_diag = {}, {}
    for s in test_systems:
        res = run_system(test, args.test_split, s, examples, store, args)
        outputs[s["name"]] = res
        rows[f"LLM: {s['name']}"] = [utterance_errors(r, x["text"], split_units) for r, x in zip(refs, res)]
        test_diag[s["name"]] = diagnostics(res, args.show, train_vocab)
    overall = {n: summarize(r) for n, r in rows.items()}
    base, resc = rows["greedy (thesis setup)"], rows["rescored top hypothesis"]
    deltas = {n: {k: paired_bootstrap(base, r, key=k, seed=args.seed) for k, _ in METRICS}
              for n, r in rows.items() if n != "greedy (thesis setup)"}
    vs_rescored = {n: {k: paired_bootstrap(resc, r, key=k, seed=args.seed) for k, _ in METRICS}
                   for n, r in rows.items() if n.startswith("LLM: ")}
    regions = sorted({c["region"] for c in test})
    per_region = {reg: {"clips": sum(c["region"] == reg for c in test),
                        **{n: summarize([r[i] for i, c in enumerate(test) if c["region"] == reg])
                           for n, r in rows.items()}} for reg in regions}
    cost = {spec: usage_cost([r for (name, _, _), r in store.data.items() if name.startswith(spec + " |")],
                             best_per_model[spec]["caller"].price) for spec in best_per_model}

    names = list(outputs)
    with (args.out_dir / "test_hyps.tsv").open("w", encoding="utf-8") as f:
        f.write("\t".join(["id", "region", "ref", "greedy", "rescored_top"] + [f"llm {n}" for n in names]
                          + ["status", "served_by"]) + "\n")
        for i, c in enumerate(test):
            first = outputs[names[0]][i]
            f.write("\t".join([c["id"], c["region"], c["ref"], c["greedy"], c["hyps"][0]]
                              + [outputs[n][i]["text"] for n in names]
                              + [first["status"], str(first["raw"].get("model"))]) + "\n")

    report = [f"Systems compared on {len(tune_sel)} {args.tune_split} clips ({len(smoke)} smoke-test clips "
              f"left out; effort {args.effort}; {args.show} hypotheses shown; chosen by {args.tune_metric}): "
              f"{chosen['name']}", "", format_table(tuning), "", "Validation:", DIAG_HEAD]
    for n, d in tune_diag.items():
        report.append(diag_line(n, d))
    report += ["", "Test:", DIAG_HEAD] + [diag_line(n, d) for n, d in test_diag.items()]
    report += ["", "Memorisation check (reference words in no shown hypothesis and not in the training text, "
               "per 1,000 reference words; much higher on test than on validation would suggest memorisation):"]
    for n, d in test_diag.items():
        report.append(f"  {n}: validation {tune_diag[n]['memorisation_check_per_1000_ref_words']}, "
                      f"test {d['memorisation_check_per_1000_ref_words']}")
    report += ["", f"Test split: {args.test_split}, {len(test)} clips", format_table(overall), "",
               f"{'system':34s}{'subs':>10s}{'dels':>10s}{'ins':>10s}   (% of reference words)"]
    for n, m in overall.items():
        report.append(f"{n[:34]:34s}{m['sub']:9.2f}%{m['del']:9.2f}%{m['ins']:9.2f}%")
    report += ["", "Change from greedy (points; negative = better), paired bootstrap 95% CI:"]
    for n, d in deltas.items():
        report.append(f"  {n}")
        for k, label in METRICS:
            mean, lo, hi = d[k]
            report.append(f"    {label:16s} {mean:+.2f}  [{lo:+.2f}, {hi:+.2f}]")
    report.append("Change from the rescored top hypothesis:")
    for n, d in vs_rescored.items():
        report.append(f"  {n}")
        for k, label in METRICS:
            mean, lo, hi = d[k]
            report.append(f"    {label:16s} {mean:+.2f}  [{lo:+.2f}, {hi:+.2f}]")
    row_names = list(rows)
    report += ["", "WER per region:", f"{'region':14s}{'clips':>6s}" + "".join(f"{n[-18:]:>20s}" for n in row_names)]
    for reg, d in per_region.items():
        report.append(f"{reg:14s}{d['clips']:6d}" + "".join(f"{d[n]['wer']:19.2f}%" for n in row_names))
    for n, d in test_diag.items():
        report += ["", f"Diagnostics on test, {n}:"] + [f"  {k}: {v}" for k, v in d.items()]
    report += ["", "Token use and cost (all saved calls, list prices on the vendor's own API):"]
    report += [f"  {spec}: {c}" for spec, c in cost.items()]
    text = "\n".join(report)
    print("\n" + text)
    (args.out_dir / "report.txt").write_text(text + "\n", encoding="utf-8")
    (args.out_dir / "metrics.json").write_text(json.dumps({
        "settings": {"models": args.models, "effort": args.effort, "shots": args.shots, "show": args.show,
                     "tune_clips": len(tune_sel), "chosen": chosen["name"],
                     "tested": [s["name"] for s in test_systems], "seed": args.seed,
                     "system_prompt": system_prompt(), "no_region": NO_REGION,
                     "tune_metric": args.tune_metric, "smoke_clips_left_out": len(smoke),
                     "fallbacks": args.fallbacks,
                     "examples": {k: [c["id"] for c in v] for k, v in examples.items()},
                     "tuning_clip_ids": sorted(in_tuning)},
        "tuning": tuning, "tuning_diagnostics": tune_diag, "test": overall,
        "bootstrap_delta_vs_greedy": {n: {k: dict(zip(("mean", "lo", "hi"), v)) for k, v in d.items()}
                                      for n, d in deltas.items()},
        "bootstrap_delta_vs_rescored": {n: {k: dict(zip(("mean", "lo", "hi"), v)) for k, v in d.items()}
                                        for n, d in vs_rescored.items()},
        "per_region": per_region, "diagnostics": test_diag, "usage": cost,
        "test_seconds": round(time.time() - t0),
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote {args.out_dir}/report.txt, metrics.json, test_hyps.tsv, responses.jsonl")


if __name__ == "__main__":
    main()
