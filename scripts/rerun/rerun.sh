#!/usr/bin/env bash
# Re-run of the thesis training on a rented GPU, recording everything needed to
# document it: hardware, software versions, timings, logs, epoch count,
# checkpoint hash and test results. See scripts/rerun/README.md.
#
# Run from the repo root, inside tmux so a dropped SSH session does not kill it:
#
#   bash scripts/rerun/rerun.sh                 # all steps, seed 2 (same as the thesis)
#   SEED=3 bash scripts/rerun/rerun.sh          # a second seed
#   bash scripts/rerun/rerun.sh train eval_new  # only some steps
#
# Steps, in order: env setup data eval_baseline eval_released train eval_new
# epochs lm pack. Each writes its own log to rerun_artifacts/<step>.log.
# `llm` (paid LLM API step), `lm_rescore` (re-run the neural LM and rescoring on an
# earlier lm step's saved outputs) and `compare` (other systems on the test clips, for the
# matched-scoring table) run only when named.

set -euo pipefail

SEED="${SEED:-2}"
ART="${ART:-rerun_artifacts}"
OUT="${OUT:-rerun_output/seed${SEED}}"
KENLM_BIN="${KENLM_BIN:-$HOME/kenlm/build/bin}"
TRAIN_CONFIG="workflows/recipes/wav2vec2/asr/configs/regspeech12-80hr.yaml"
EVAL_CONFIG="workflows/recipes/wav2vec2/asr/eval/configs/regspeech12-test.yaml"
RELEASED_URL="https://huggingface.co/cykyy/bn-regional-asr-300m/resolve/main/model.pt"
RELEASED_SHA256="6fa100c22acc2b31b230b03ce8d0c0bcb9a4d5d2ed8f32903dd5d1dd819a582a"
ASSETS="$PWD/$ART/fairseq2_assets"

mkdir -p "$ART" "$ASSETS"
export FAIRSEQ2_USER_ASSET_DIR="$ASSETS"

if [[ ! -f "$TRAIN_CONFIG" ]]; then
    echo "Run this from the root of the omnilingual-asr repo (branch rayth1)." >&2
    exit 1
fi

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
note() { echo "$(stamp) $*" | tee -a "$ART/timeline.txt"; }

seed_overrides() {
    if [[ "$SEED" != "2" ]]; then
        echo "--config common.seed=$SEED --config dataset.asr_task_config.seed=$SEED"
    fi
}

run_dir() {
    # fairseq2 names the run folder ws_<number of GPUs>.<hash>
    local d
    d=$(ls -d "$OUT"/ws_*.* 2>/dev/null | head -1)
    if [[ -z "$d" ]]; then
        echo "No training run found under $OUT" >&2
        exit 1
    fi
    echo "$d"
}

step_env() {
    {
        echo "== date"; stamp
        echo "== git"; git rev-parse HEAD; git status --short
        echo "== GPU"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
        nvidia-smi
        echo "== CPU / RAM / disk"; nproc; free -g || true; df -h .
        echo "== Python"; python --version
        echo "== packages"; pip freeze
    } > "$ART/env.txt" 2>&1
    grep -A1 "^name" "$ART/env.txt" | head -2
}

step_setup() {
    if command -v apt-get >/dev/null && [[ "$(id -u)" == "0" ]]; then
        apt-get update -qq
        apt-get install -y -qq libsndfile1 tmux build-essential cmake \
            libboost-system-dev libboost-thread-dev libboost-program-options-dev \
            libboost-test-dev libeigen3-dev zlib1g-dev libbz2-dev liblzma-dev
    else
        echo "Not root or no apt-get: install libsndfile1 (and cmake + boost for KenLM) yourself."
    fi
    pip install -e .
    pip install kagglehub pandas openpyxl soundfile tqdm tensorboard pyctcdecode flashlight-text \
        anthropic openai https://github.com/kpu/kenlm/archive/master.zip
    # fairseq2 0.6 pins torch 2.8 and NumPy 1.x. Without these pins pip can pull a newer
    # torchaudio (crashes on import) and a pyarrow that needs NumPy 2 (seen in testing).
    pip install "torchaudio==2.8.0" "pyarrow>=20,<21"
    if [[ ! -x "$KENLM_BIN/lmplz" ]]; then
        rm -rf "$HOME/kenlm"
        git clone -q https://github.com/kpu/kenlm.git "$HOME/kenlm"
        mkdir -p "$HOME/kenlm/build"
        (cd "$HOME/kenlm/build" && cmake .. >/dev/null && make -j"$(nproc)" lmplz build_binary)
    fi
    python -c "import fairseq2, torch, torchaudio, pyarrow, pyctcdecode, kenlm; from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline; print('fairseq2', fairseq2.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
    # lmplz --help exits non-zero, so check that the binaries exist instead of running them.
    [[ -x "$KENLM_BIN/lmplz" && -x "$KENLM_BIN/build_binary" ]] && echo "KenLM binaries OK"
}

step_data() {
    # Needs Kaggle credentials: ~/.kaggle/kaggle.json or KAGGLE_USERNAME + KAGGLE_KEY.
    python prepare_regspeech12.py
    wc -l dataset/regspeech12/data_manifest/*.tsv
}

eval_into() {
    # eval_into <output folder> <extra --config arguments...>
    local dest="$1"; shift
    python -m workflows.recipes.wav2vec2.asr.eval "$@" --config-file "$EVAL_CONFIG" "$dest"
    cat "$dest"/ws_*/metrics/eval.jsonl
}

step_eval_baseline() {
    # Zero-shot base model. Thesis: WER 97.93%, UER 81.74%.
    eval_into "$ART/eval_baseline" --config model.name=omniASR_CTC_300M_v2 --config model.path=null
}

step_eval_released() {
    # The model published on Hugging Face, on the full test split. Thesis: WER 72.97%, UER 35.44%.
    local pt="$PWD/$ART/released/model.pt"
    mkdir -p "$(dirname "$pt")"
    [[ -f "$pt" ]] || curl -sSL -o "$pt" "$RELEASED_URL"
    echo "$RELEASED_SHA256  $pt" | sha256sum -c -
    cat > "$ASSETS/released_300m.yaml" <<EOF
name: released_300m
model_family: wav2vec2_asr
model_arch: 300m_v2
checkpoint: $pt
tokenizer_ref: omniASR_tokenizer_written_v2
EOF
    eval_into "$ART/eval_released" --config model.name=released_300m --config model.path=null
}

step_train() {
    note "train start (seed $SEED)"
    # The seed overrides go before --config-file: --config takes several values and would
    # otherwise swallow the output folder.
    # shellcheck disable=SC2046
    python -m workflows.recipes.wav2vec2.asr $(seed_overrides) --config-file "$TRAIN_CONFIG" "$OUT" \
        2>&1 | tee "$ART/train_seed${SEED}.log"
    note "train end (seed $SEED)"
}

step_eval_new() {
    local run ckpt
    run=$(run_dir)
    ckpt="$run/checkpoints/step_10000/model"
    eval_into "$ART/eval_seed${SEED}_step10000" --config model.path="$ckpt" \
        --config model.family=wav2vec2_asr --config model.arch=300m_v2
    sha256sum "$ckpt"/pp_00/tp_00/sdp_00.pt | tee "$ART/checkpoint_seed${SEED}.sha256"
}

step_epochs() {
    python scripts/calculate_epochs.py --output-dir "$(run_dir)" \
        --manifest dataset/regspeech12/data_manifest/train.tsv | tee "$ART/epochs_seed${SEED}.txt"
}

LM_DIR="$ART/lm"
TRAIN_TXT=dataset/regspeech12/data_manifest/train.wrd
VALID_TXT=dataset/regspeech12/data_manifest/valid.wrd

step_lm() {
    # Language-model decoding of the released model (scripts/lm/README.md). Every LM
    # learns from training transcripts only; every setting is chosen on validation;
    # the test split is decoded once per system.
    # LM_SMOKE=1: a quick end-to-end check on 60 clips per split with a tiny grid, to catch
    # errors on real data before the full run. Its numbers mean nothing.
    local limit=() word_orders=(3 4 5) token_orders=(4 5 6) nlm_args=() grid=() o
    if [[ "${LM_SMOKE:-0}" == "1" ]]; then
        limit=(--limit 60); word_orders=(4); token_orders=(6); nlm_args=(--epochs 1)
        grid=(--tune-limit 30 --alphas 0.5 --betas 1 --token-alphas 0.1 0.3 0.6 --token-betas 0 2 4)
    fi
    note "lm: dump logits"
    python scripts/lm/dump_logits.py --model-card released_300m --splits valid test \
        --out-dir "$LM_DIR/logits" "${limit[@]}"
    note "lm: build n-grams"
    for o in "${word_orders[@]}"; do
        python scripts/lm/build_lm.py --text "$TRAIN_TXT" --order "$o" --mode raw \
            --out-dir "$LM_DIR/lm_word_raw_$o" --kenlm-bin "$KENLM_BIN"
    done
    for o in "${token_orders[@]}"; do
        python scripts/lm/build_lm.py --text "$TRAIN_TXT" --unit token --order "$o" --mode raw \
            --labels "$LM_DIR/logits/labels.json" --out-dir "$LM_DIR/lm_token_raw_$o" --kenlm-bin "$KENLM_BIN"
    done
    note "lm: neural LM"
    python scripts/lm/nlm.py --train-text "$TRAIN_TXT" --valid-text "$VALID_TXT" \
        --labels "$LM_DIR/logits/labels.json" --out-dir "$LM_DIR/nlm" "${nlm_args[@]}"
    note "lm: decode"
    python scripts/lm/decode_lm.py --logits-dir "$LM_DIR/logits" \
        --lm "$LM_DIR"/lm_word_raw_*/lm.*gram.bin "$LM_DIR"/lm_token_raw_*/lm.*gram.bin \
        --out-dir "$LM_DIR/results" "${grid[@]}"
    # Rescoring uses the word and token LM that decode_lm.py chose on validation.
    note "lm: rescore"
    local chosen="$LM_DIR/results/metrics.json"
    python scripts/lm/rescore_nbest.py --logits-dir "$LM_DIR/logits" --nbest-dir "$LM_DIR/results" \
        --word-lm "$(python -c "import json;print(json.load(open('$chosen'))['chosen']['word']['lm'])")" \
        --token-lm "$(python -c "import json;print(json.load(open('$chosen'))['chosen']['token']['lm'])")" \
        --nlm "$LM_DIR/nlm" --out-dir "$LM_DIR/rescore"
    python scripts/lm/analyze.py --train-text "$TRAIN_TXT" \
        --hyps "$LM_DIR/results/test_hyps.tsv" "$LM_DIR/rescore/test_hyps.tsv" --out "$LM_DIR/analysis.txt"
    note "lm: done"
}

step_lm_rescore() {
    # Re-run only the neural LM and the rescoring, reusing the saved model scores
    # ($LM_DIR/logits) and n-best lists ($LM_DIR/results) of an earlier `lm` step. The
    # n-gram files are rebuilt (seconds) because they are not kept between runs.
    # NLM_EPOCHS (default 60) caps training; it stops early once validation stops improving.
    local chosen="$LM_DIR/results/metrics.json" kind dir order unit
    [[ -f "$chosen" && -f "$LM_DIR/logits/labels.json" ]] || { echo "Need $chosen and $LM_DIR/logits from an earlier lm step" >&2; exit 1; }
    note "lm_rescore: rebuild the chosen n-grams"
    for kind in word token; do
        dir=$(dirname "$(python -c "import json;print(json.load(open('$chosen'))['chosen']['$kind']['lm'])")")
        order=$(basename "$dir" | grep -o '[0-9]*$')
        unit=(); [[ "$kind" == token ]] && unit=(--unit token --labels "$LM_DIR/logits/labels.json")
        python scripts/lm/build_lm.py --text "$TRAIN_TXT" --order "$order" --mode raw "${unit[@]}" \
            --out-dir "$dir" --kenlm-bin "$KENLM_BIN"
    done
    note "lm_rescore: neural LM"
    rm -rf "$LM_DIR/nlm"
    python scripts/lm/nlm.py --train-text "$TRAIN_TXT" --valid-text "$VALID_TXT" \
        --labels "$LM_DIR/logits/labels.json" --out-dir "$LM_DIR/nlm" --epochs "${NLM_EPOCHS:-60}"
    note "lm_rescore: rescore"
    python scripts/lm/rescore_nbest.py --logits-dir "$LM_DIR/logits" --nbest-dir "$LM_DIR/results" \
        --word-lm "$(python -c "import json;print(json.load(open('$chosen'))['chosen']['word']['lm'])")" \
        --token-lm "$(python -c "import json;print(json.load(open('$chosen'))['chosen']['token']['lm'])")" \
        --nlm "$LM_DIR/nlm" --out-dir "$LM_DIR/rescore"
    python scripts/lm/analyze.py --train-text "$TRAIN_TXT" \
        --hyps "$LM_DIR/results/test_hyps.tsv" "$LM_DIR/rescore/test_hyps.tsv" --out "$LM_DIR/analysis.txt"
    note "lm_rescore: done"
}

step_compare() {
    # Other systems on the same test clips, for the matched-scoring table
    # (scripts/compare/). Each model writes its TSV as it goes, so a stopped job keeps what
    # it finished; a failure of one model does not stop the others.
    # COMPARE_LIMIT=20 runs a quick check on 20 clips.
    local out="$ART/compare" limit=()
    [[ -n "${COMPARE_LIMIT:-}" ]] && limit=(--limit "$COMPARE_LIMIT")
    mkdir -p "$out"
    # transformers pinned to 5.27.0: the 10 Dec 2026 MMS/Whisper job did not log its version, but its
    # error trace matches the line numbers of 5.27.0.
    pip install -q "transformers==5.27.0" bnunicodenormalizer
    # The container's scipy needs numpy 2; setup installs numpy 1.26, so use a scipy that works with it.
    pip install -q "scipy<1.15"
    # env.txt is written before these installs, so record their versions here.
    note "compare: packages $(pip freeze | grep -iE '^(transformers|huggingface[-_]hub|tokenizers|bnunicodenormalizer|scipy)==' | tr '\n' ' ')"
    note "compare: BRDialect"
    python scripts/compare/transcribe_brdialect.py --split test --out "$out/brdialect.tsv" "${limit[@]}" \
        || note "compare: BRDialect FAILED"
    note "compare: omniASR_CTC_7B_v2"
    python scripts/compare/transcribe_omni.py --model-card omniASR_CTC_7B_v2 --out "$out/omni_ctc_7b_v2.tsv" \
        --batch-size 4 "${limit[@]}" || note "compare: omniASR_CTC_7B_v2 FAILED"
    rm -rf "$HOME/.cache/fairseq2/assets" 2>/dev/null || true  # free the disk before the next 7B model
    note "compare: omniASR_LLM_7B_v2"
    python scripts/compare/transcribe_omni.py --model-card omniASR_LLM_7B_v2 --lang ben_Beng \
        --out "$out/omni_llm_7b_v2.tsv" --batch-size 2 "${limit[@]}" || note "compare: omniASR_LLM_7B_v2 FAILED"
    note "compare: MMS 1B all"
    python scripts/compare/transcribe_hf.py --system mms --split test --out "$out/mms_1b_all.tsv" \
        "${limit[@]}" || note "compare: MMS FAILED"
    note "compare: Whisper large-v3"
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/compare/transcribe_hf.py --system whisper --split test --out "$out/whisper_large_v3.tsv" \
        --batch-size 4 --chunk 32 "${limit[@]}" || note "compare: Whisper FAILED"
    note "compare: done"
}

step_llm() {
    # Optional, paid: LLMs correct the rescored n-best lists (scripts/lm/llm_correct.py).
    # Not part of the default steps. Default models: Claude (ANTHROPIC_API_KEY or
    # `ant auth login`) and GPT (OPENAI_API_KEY); override with LLM_MODELS, e.g.
    # LLM_MODELS="bedrock:claude-opus-5-5 openai:gpt-6.2-astra". Only needs the small
    # rescored_*.jsonl files, so it can also run on a laptop after the GPU job.
    # shellcheck disable=SC2086
    python scripts/lm/llm_correct.py --rescored-dir "$LM_DIR/rescore" --labels "$LM_DIR/logits/labels.json" \
        --train-text "$TRAIN_TXT" --models ${LLM_MODELS:-anthropic:claude-opus-5-5 openai:gpt-6.2-astra} \
        --test-all-models --out-dir "$LM_DIR/llm"
    python scripts/lm/analyze.py --train-text "$TRAIN_TXT" --hyps "$LM_DIR/results/test_hyps.tsv" \
        "$LM_DIR/rescore/test_hyps.tsv" "$LM_DIR/llm/test_hyps.tsv" --out "$LM_DIR/analysis.txt"
}

step_pack() {
    local run
    run=$(run_dir)
    mkdir -p "$ART/run_seed${SEED}"
    cp -r "$run/config.yaml" "$run/logs" "$run/tb" "$ART/run_seed${SEED}/" 2>/dev/null || true
    local tarball
    tarball="rerun_seed${SEED}_$(date -u +%Y%m%d).tar.gz"
    # Large files stay out: checkpoints, the downloaded model, LM binaries and saved scores.
    tar --exclude='*.pt' --exclude='*.bin' --exclude='*.arpa' --exclude='*.npz' \
        --exclude='corpus.txt' -czf "$tarball" "$ART"
    ls -lh "$tarball"
    echo "Copy it to your computer, e.g.: scp <user>@<host>:$PWD/$tarball ."
}

ALL=(env setup data eval_baseline eval_released train eval_new epochs lm pack)
STEPS=("$@")
[[ ${#STEPS[@]} -eq 0 ]] && STEPS=("${ALL[@]}")

for s in "${STEPS[@]}"; do
    if ! declare -F "step_$s" >/dev/null; then
        echo "Unknown step '$s'. Steps: ${ALL[*]} lm_rescore compare llm" >&2
        exit 1
    fi
    note "step $s: start"
    "step_$s" 2>&1 | tee "$ART/$s.log"
    note "step $s: done"
done
