# Language-model decoding for the CTC model

The thesis model decodes greedily: it picks the best letter in each frame and never checks
whether the words are real. These scripts add language models on top of the same model,
in three tiers. Nothing in the model or its training changes; the audio model runs once.

| Tier | What | Script |
|---|---|---|
| 1 | Beam search + **word n-gram** (KenLM, pyctcdecode) | `decode_lm.py` |
| 2 | Beam search + **token n-gram** over the model's own letters (lexicon-free flashlight decoder), so unseen dialect spellings are scored letter by letter | `decode_lm.py` |
| 2 | **n-best rescoring**: pool both beams, rescore with the model's own score, both n-grams and a small **neural LM** (`nlm.py`) | `rescore_nbest.py` |
| 3 | **LLM correction** (optional, paid): an LLM reads the rescored top hypotheses and writes the transcript, keeping dialect spelling. Claude and GPT are compared under the same protocol | `llm_correct.py` |
| — | Vocabulary analysis: how each system handles words not in the training text | `analyze.py` |

## Rules (what makes the result valid)

- Every LM (word, token, neural) learns from **training transcripts only**. The scripts
  refuse files named `valid`, `test` or `dev` as training text.
- Every setting (LM file, weights, prompt variant) is **chosen on the validation split**.
  The test split is decoded **once** per system. Never re-tune after looking at test.
- LLM few-shot examples come from validation only, never test, never the clip itself.
- Every LLM x prompt variant is compared on the same validation clips; the test split
  is run once per model, with that model's best variant.
- Report greedy next to every new row, with the paired-bootstrap 95% interval the scripts
  print, and the n-best oracle (the best any rescorer or LLM could do with these lists).

## Steps

| Step | Script | Where | Needs |
|---|---|---|---|
| 1 | `dump_logits.py` | GPU server | fairseq2 env, model, RegSpeech12 audio |
| 2 | `build_lm.py` (word and token) | anywhere | KenLM binaries `lmplz`, `build_binary` |
| 3 | `nlm.py` | GPU helps; CPU works | PyTorch |
| 4 | `decode_lm.py` | CPU, many cores help | `pyctcdecode`, `kenlm`, `flashlight-text`, `torchaudio` |
| 5 | `rescore_nbest.py` | CPU | as step 4 |
| 6 | `llm_correct.py` (optional) | anywhere | `anthropic`, `openai`; a Claude API key (or AWS credentials for Bedrock) and an OpenAI API key |
| 7 | `analyze.py` | anywhere | nothing extra |
| check | `selftest.py` | anywhere | as steps 4–7 (no model, no GPU, no API) |

On the AWS / rented-GPU route, `scripts/rerun/rerun.sh` runs steps 1–5 and 7 as its `lm`
step (after `env setup data eval_released`), and step 6 as its separate `llm` step.

- `LM_SMOKE=1 bash scripts/rerun/rerun.sh lm` runs the whole pipeline on 60 clips per split
  with a tiny grid (about 2 minutes after setup), to catch errors on real data before the
  full run. Its numbers mean nothing.
- `bash scripts/rerun/rerun.sh lm_rescore` re-runs only the neural LM and the rescoring on
  an earlier `lm` step's saved scores and n-best lists (`NLM_EPOCHS`, default 60, with early
  stopping), without repeating the decoding grid.
- Rescoring pools the n-best lists of beam search without an LM, with the word LM and with
  the token LM. The lexicon-free decoder has no per-letter bonus, so the token LM in the
  first pass tends to delete words; it is most useful as a rescoring feature.

## Install

```bash
pip install pyctcdecode flashlight-text anthropic openai https://github.com/kpu/kenlm/archive/master.zip
```

KenLM binaries (Ubuntu):

```bash
sudo apt install build-essential cmake libboost-system-dev libboost-thread-dev libboost-program-options-dev libboost-test-dev libeigen3-dev zlib1g-dev libbz2-dev liblzma-dev
git clone https://github.com/kpu/kenlm.git ~/kenlm && cd ~/kenlm && mkdir -p build && cd build && cmake .. && make -j"$(nproc)" lmplz build_binary
```

Check everything except the real model works:

```bash
python scripts/lm/selftest.py
```

It builds fake model scores from real Bangla transcripts and runs every script end to end
(LLM step with `--provider mock`, no API call). It should end with `SELFTEST PASSED`. Its
numbers mean nothing; it only shows the pipeline runs.

## Run by hand

All commands from the repo root. `M=dataset/regspeech12/data_manifest`.

**1. Save the model's scores** for valid and test:

```bash
python scripts/lm/dump_logits.py --model-card bn_regional_CTC_300M_v2 --manifest-dir dataset/regspeech12/data_manifest --splits valid test --out-dir lm_work/logits
```

**Stop here if the numbers are off.** It prints greedy WER and UER for test. They should be
close to the thesis: **WER 72.97%**, **UER about 35.4–35.5%**.

**2. Build the n-grams** (orders are tried on validation in step 4):

```bash
python scripts/lm/build_lm.py --text dataset/regspeech12/data_manifest/train.wrd --order 4 --out-dir lm_work/lm_word_raw_4 --kenlm-bin ~/kenlm/build/bin
```

```bash
python scripts/lm/build_lm.py --text dataset/regspeech12/data_manifest/train.wrd --unit token --labels lm_work/logits/labels.json --order 6 --out-dir lm_work/lm_token_raw_6 --kenlm-bin ~/kenlm/build/bin
```

`rerun.sh` builds word orders 3, 4, 5 and token orders 4, 5, 6. KenLM and the decoders
that load it are built for at most 6-grams; longer context comes from the neural LM.

**3. Train the neural LM:**

```bash
python scripts/lm/nlm.py --train-text dataset/regspeech12/data_manifest/train.wrd --valid-text dataset/regspeech12/data_manifest/valid.wrd --labels lm_work/logits/labels.json --out-dir lm_work/nlm
```

**4. Tune and decode** (all LMs at once; each kind is tuned separately):

```bash
python scripts/lm/decode_lm.py --logits-dir lm_work/logits --lm lm_work/lm_word_raw_*/lm.*gram.bin lm_work/lm_token_raw_*/lm.*gram.bin --out-dir lm_work/results
```

Tries every LM × alpha × beta on 600 random validation clips (`--tune-limit 0` = all), then
decodes test once per kind and saves the top 16 hypotheses of each clip (`nbest_*.jsonl`).

**5. Rescore the pooled n-best** with the word and token LM that step 4 chose
(see `lm_work/results/metrics.json` → `chosen`):

```bash
python scripts/lm/rescore_nbest.py --logits-dir lm_work/logits --nbest-dir lm_work/results --word-lm lm_work/lm_word_raw_4/lm.4gram.bin --token-lm lm_work/lm_token_raw_6/lm.6gram.bin --nlm lm_work/nlm --out-dir lm_work/rescore
```

**6. LLM correction (optional, paid).** Look at a prompt first, without calling the API:

```bash
python scripts/lm/llm_correct.py --rescored-dir lm_work/rescore --dry-run
```

API keys go in your own terminal, never in a file in the repo:
`ANTHROPIC_API_KEY` (or `ant auth login`) for Claude, `OPENAI_API_KEY` for GPT. For
Claude through Amazon Bedrock instead, use the model spec `bedrock:claude-opus-5-5`
with your AWS login (and `--aws-region`).

```bash
python scripts/lm/llm_correct.py --rescored-dir lm_work/rescore --labels lm_work/logits/labels.json --train-text dataset/regspeech12/data_manifest/train.wrd --models anthropic:claude-opus-5-5 openai:gpt-6.2-astra --test-all-models --out-dir lm_work/llm
```

For each model it compares zero-shot and 5-shot prompts on the same 300 validation clips
and picks by `--tune-metric` (default `nwer`: WER without punctuation and without the `<>`
marker, so copying transcription conventions from the examples cannot decide the choice).
The tuning sample leaves out the 50 clips earlier smoke tests used (`--exclude-smoke 50`).
The 5 examples are drawn once from other validation clips, outside the tuning sample, and
are the same for every validation and test clip (one set per region, or one set for all with
`--no-region`), so validation measures exactly the prompt test uses; their ids are saved in
`metrics.json`. With `--test-all-models` every model then runs on all 2,132 test clips
with its own best variant; without it, only the overall best runs on test. Reasoning
effort is the same setting for every model (`--effort low` by default; it does not mean
equal compute across vendors, so compare tokens and cost too). Claude's server-side refusal
fallback is off unless `--fallbacks` is given, so every answer comes from the named model. Every answer is saved to
`responses.jsonl` as it arrives, so a stopped run resumes without paying twice. The report
prints each model's tokens and cost at its vendor's list price.

Region: at real inference the region is unknown, so `--no-region` (no region line; one
fixed set of mixed-region examples) is the realistic main setting. Without the flag the LLM
is told the true region (from the file name) and gets same-region examples: an upper bound
on what a dialect router could add. It mixes two things (the region line and same-region
examples); say so when reporting it.

Errors: a bad or missing API key, no access, or an unknown model stops the run at once and
saves nothing for the failed calls. Any other failed call is saved as an error (that clip
falls back to the top hypothesis) and is called again on the next run.

Smoke test first (a few cents): add `--tune-limit 10 --validation-only`. It runs every
model and prompt variant on 10 validation clips, prints the WER, any errors or refusals,
and the tokens and cost so far, and stops before test. Use a fresh `--out-dir` for it, so
the real run starts from a clean `responses.jsonl`.

**7. Vocabulary analysis:**

```bash
python scripts/lm/analyze.py --train-text dataset/regspeech12/data_manifest/train.wrd --hyps lm_work/results/test_hyps.tsv lm_work/rescore/test_hyps.tsv lm_work/llm/test_hyps.tsv --out lm_work/analysis.txt
```

## What you get

- `results/report.txt`: greedy, beam without LM, beam + word LM, beam + token LM on test;
  substitutions / deletions / insertions; bootstrap intervals; WER per region.
- `rescore/report.txt`: the same for n-gram rescoring, n-gram + neural rescoring, and the
  n-best oracle.
- `llm/report.txt`: validation comparison of every model and prompt variant, the test
  result against greedy and against the rescored top hypothesis, and diagnostics on
  validation and test: the change in word errors split exactly into repaired words, damaged
  words and the change in inserted words (text-only correctors are known to break words
  that were already right), clips that got better or worse, how often the LLM changed the
  text, refusals, words it wrote that were in none of the hypotheses (how many are only
  `<>` or punctuation, how many are right, how many are outside the training vocabulary),
  and a memorisation check: reference words in no hypothesis and not in the training text,
  per 1,000 words, on validation vs test (RegSpeech12 is public).
- `analysis.txt`: accuracy on in-vocabulary vs out-of-vocabulary reference words per system,
  and how many output words are outside the training vocabulary, per region.
- `test_hyps.tsv` in each folder: every clip's reference and each system's output.

## Notes for the paper

- Say what text each LM learned from and its size (`lm_info.json`, `nlm_info.json`).
- The word n-gram does not forbid unseen words; it gives each a fixed penalty
  (`--unk-score-offset`, default −10), so it pushes towards known words.
- LLM correction: name each model, effort, prompt (saved in `llm/metrics.json`), number of
  hypotheses shown, and that the test transcripts (text only) were sent to third-party
  APIs. Report repaired/damaged words and the memorisation and standardisation
  diagnostics next to the WER.
- Regions come from the audio filenames (`test_<region>_NNNN.wav`).
