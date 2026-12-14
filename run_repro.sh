#!/usr/bin/env bash

# arrête immédiatement le script en cas d'erreur
set -Eeuo pipefail

DATA_DIR="${DATA_DIR:-/workspace/data}"
RESULTS_DIR="${RESULTS_DIR:-/workspace/results}"
CODE_DIR="/workspace/npc_gzip/original_codebase"

MODE="${MODE:-all}"
NUM_WORKERS="${NUM_WORKERS:-6}"
FEWSHOT_REPEATS="${FEWSHOT_REPEATS:-5}"
FEWSHOT_TEST_PER_CLASS="${FEWSHOT_TEST_PER_CLASS:-100}"

DBPEDIA_TEST_SAMPLES="${DBPEDIA_TEST_SAMPLES:-1500}"
SOGOU_TEST_SAMPLES="${SOGOU_TEST_SAMPLES:-1500}"
YAHOO_TEST_SAMPLES="${YAHOO_TEST_SAMPLES:-1000}"
TEST_CHUNK_SIZE="${TEST_CHUNK_SIZE:-500}"
TEST_OFFSET="${TEST_OFFSET:-0}"

export NUM_WORKERS
export HF_HOME="$DATA_DIR/.huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export SCIKIT_LEARN_DATA="$DATA_DIR/.scikit-learn"

cd "$CODE_DIR"
mkdir -p "$RESULTS_DIR"

echo "=========================================="
echo "       NPC-GZIP REPRODUCTION"
echo "=========================================="
echo "Mode: $MODE"
echo "Workers: $NUM_WORKERS"
echo "Few-shot repetitions: $FEWSHOT_REPEATS"
echo "Results: $RESULTS_DIR"
echo

prepare_datasets() {
    python -u /workspace/prepare_datasets.py
}

run_full() {
    local dataset="$1"
    local data_dir="$2"
    local output_dir="$RESULTS_DIR/full/$dataset"
    local distance_dir="$output_dir/distance/$dataset/gzip"

    mkdir -p "$output_dir"

    # Ne pas mélanger des matrices d'une ancienne exécution avec les nouvelles.
    # Le code original ne stocke pas de manifeste permettant de les distinguer.
    if [[ -d "$distance_dir" ]] && \
       find "$distance_dir" -maxdepth 1 -type f -name '*.npy' -print -quit | grep -q .; then
        echo "ERROR: des matrices existent déjà dans:"
        echo "  $distance_dir"
        echo "Utilise un nouveau RESULTS_DIR ou supprime explicitement cet ancien dossier."
        return 1
    fi

    echo
    echo "=========================================="
    echo "FULL DATASET: $dataset"
    echo "=========================================="

    # 1. Calcul et enregistrement des distances.
    python -u main_text.py \
        --dataset "$dataset" \
        --data_dir "$data_dir" \
        --compressor gzip \
        --all_train \
        --all_test \
        --record \
        --para \
        --k 2 \
        --output_dir "$output_dir" \
        2>&1 | tee "$output_dir/distance.log"

    # 2. Calcul de l'accuracy depuis les matrices enregistrées.
    python -u main_text.py \
        --dataset "$dataset" \
        --data_dir "$data_dir" \
        --compressor gzip \
        --all_train \
        --all_test \
        --record \
        --score \
        --para \
        --k 2 \
        --distance_fn "$distance_dir" \
        --output_dir "$output_dir" \
        2>&1 | tee "$output_dir/score.log"

    echo "Finished full-data experiment: $dataset"
}

get_large_test_samples() {
    case "$1" in
        DBpedia)      echo "$DBPEDIA_TEST_SAMPLES" ;;
        SogouNews)    echo "$SOGOU_TEST_SAMPLES" ;;
        YahooAnswers) echo "$YAHOO_TEST_SAMPLES" ;;
        *) echo "Dataset large inconnu : $1" >&2; return 1 ;;
    esac
}

get_large_class_num() {
    case "$1" in
        DBpedia)      echo "14" ;;
        SogouNews)    echo "5" ;;
        YahooAnswers) echo "10" ;;
        *) echo "Dataset large inconnu : $1" >&2; return 1 ;;
    esac
}

run_large_full_chunked() {
    local dataset="$1"
    local data_dir="$2"
    local target_samples
    target_samples="$(get_large_test_samples "$dataset")"
    local class_num
    class_num="$(get_large_class_num "$dataset")"
    local chunk_size="${TEST_CHUNK_SIZE:-500}"
    local start_offset="${TEST_OFFSET:-0}"
    local output_dir="$RESULTS_DIR/full/$dataset"
    local distance_dir="$output_dir/distance/custom/gzip"

    mkdir -p "$output_dir"

    echo
    echo "=========================================="
    echo "LARGE FULL DATASET (CHUNKED): $dataset"
    echo "Target test samples: $target_samples | Chunk size: $chunk_size | Start offset: $start_offset"
    echo "=========================================="

    local current="$start_offset"
    while (( current < target_samples )); do
        local remaining=$(( target_samples - current ))
        local step=$(( remaining < chunk_size ? remaining : chunk_size ))
        local next_idx=$(( current + step ))

        echo
        echo "------------------------------------------"
        echo "$dataset test indices [$current : $next_idx)"
        echo "------------------------------------------"

        python -u main_text.py \
            --dataset "custom" \
            --class_num "$class_num" \
            --data_dir "$data_dir" \
            --compressor gzip \
            --all_train \
            --test_idx_start "$current" \
            --test_idx_end "$next_idx" \
            --record \
            --para \
            --k 2 \
            --output_dir "$output_dir" \
            2>&1 | tee -a "$output_dir/distance.log"

        current="$next_idx"
    done

    if [[ -d "$distance_dir" ]]; then
        python -u main_text.py \
            --dataset "custom" \
            --class_num "$class_num" \
            --data_dir "$data_dir" \
            --compressor gzip \
            --all_train \
            --all_test \
            --record \
            --score \
            --para \
            --k 2 \
            --distance_fn "$distance_dir" \
            --output_dir "$output_dir" \
            2>&1 | tee "$output_dir/score.log"
    fi

    echo "Finished large-data experiment: $dataset"
}

run_fewshot_dataset() {
    local dataset="$1"
    local data_dir="$2"
    local shot="$3"
    local trial="$4"
    local class_num="${5:-}"
    local output_dir="$RESULTS_DIR/fewshot/${dataset}/${shot}shot/trial_${trial}"

    mkdir -p "$output_dir"

    echo
    echo "=========================================="
    echo "FEW-SHOT: $dataset"
    echo "Shots per class: $shot"
    echo "Trial: $trial"
    echo "=========================================="

    if [[ -n "$class_num" ]]; then
        python -u main_text.py \
            --dataset "custom" \
            --class_num "$class_num" \
            --data_dir "$data_dir" \
            --compressor gzip \
            --num_train "$shot" \
            --num_test "$FEWSHOT_TEST_PER_CLASS" \
            --para \
            --k 2 \
            --output_dir "$output_dir" \
            2>&1 | tee "$output_dir/run.log"
    else
        python -u main_text.py \
            --dataset "$dataset" \
            --data_dir "$data_dir" \
            --compressor gzip \
            --num_train "$shot" \
            --num_test "$FEWSHOT_TEST_PER_CLASS" \
            --para \
            --k 2 \
            --output_dir "$output_dir" \
            2>&1 | tee "$output_dir/run.log"
    fi
}

run_fewshot_agnews() {
    local shot="$1"
    local trial="$2"
    run_fewshot_dataset "AG_NEWS" "$DATA_DIR/torchtext" "$shot" "$trial"
}

run_fewshot_dbpedia() {
    local shot="$1"
    local trial="$2"
    run_fewshot_dataset "DBpedia" "$DATA_DIR/hf_custom/DBpedia" "$shot" "$trial" "14"
}

run_fewshot_sogou() {
    local shot="$1"
    local trial="$2"
    run_fewshot_dataset "SogouNews" "$DATA_DIR/hf_custom/SogouNews" "$shot" "$trial" "5"
}

run_fewshot_ood() {
    local dataset="$1"
    local data_dir="$2"
    local trial="$3"
    local output_dir="$RESULTS_DIR/fewshot_ood/${dataset}/5shot/trial_${trial}"

    mkdir -p "$output_dir"

    echo
    echo "=========================================="
    echo "OOD FEW-SHOT: $dataset"
    echo "Shots per class: 5"
    echo "Trial: $trial"
    echo "=========================================="

    # 5 exemples par classe dans le train; tout le split test est évalué.
    python -u main_text.py \
        --dataset "$dataset" \
        --data_dir "$data_dir" \
        --compressor gzip \
        --num_train 5 \
        --all_test \
        --para \
        --k 2 \
        --output_dir "$output_dir" \
        2>&1 | tee "$output_dir/run.log"
}

run_all_full() {
    run_full "AG_NEWS" "$DATA_DIR/torchtext"
    run_full "20News" "$DATA_DIR"
    run_full "Ohsumed_single" "$DATA_DIR/Ohsumed"
    run_full "R8" "$DATA_DIR/R8"
    run_full "R52" "$DATA_DIR/R52"
    run_full "kinnews" "$DATA_DIR"
    run_full "kirnews" "$DATA_DIR"
    run_full "swahili" "$DATA_DIR"
    run_full "filipino" "$DATA_DIR/filipino"
    run_large_full_chunked "DBpedia" "$DATA_DIR/hf_custom/DBpedia"
    run_large_full_chunked "SogouNews" "$DATA_DIR/hf_custom/SogouNews"
    run_large_full_chunked "YahooAnswers" "$DATA_DIR/hf_custom/YahooAnswers"
}

run_all_ood_fewshot() {
    for trial in $(seq 1 "$FEWSHOT_REPEATS"); do
        run_fewshot_ood "kinnews" "$DATA_DIR" "$trial"
        run_fewshot_ood "kirnews" "$DATA_DIR" "$trial"
        run_fewshot_ood "filipino" "$DATA_DIR/filipino" "$trial"
        run_fewshot_ood "swahili" "$DATA_DIR" "$trial"
    done
}

run_all_fewshot() {
    for shot in 5 10 50 100; do
        for trial in $(seq 1 "$FEWSHOT_REPEATS"); do
            run_fewshot_agnews "$shot" "$trial"
            run_fewshot_dbpedia "$shot" "$trial"
            run_fewshot_sogou "$shot" "$trial"
        done
    done

    run_all_ood_fewshot
}

case "$MODE" in
    prepare)
        prepare_datasets
        echo "Datasets prepared. No Gzip experiment launched."
        ;;
    full)
        prepare_datasets
        run_all_full
        ;;
    fewshot)
        prepare_datasets
        run_all_fewshot
        ;;
    fewshot_dbpedia)
        prepare_datasets
        for shot in 5 10 50 100; do
            for trial in $(seq 1 "$FEWSHOT_REPEATS"); do
                run_fewshot_dbpedia "$shot" "$trial"
            done
        done
        ;;
    fewshot_sogou)
        prepare_datasets
        for shot in 5 10 50 100; do
            for trial in $(seq 1 "$FEWSHOT_REPEATS"); do
                run_fewshot_sogou "$shot" "$trial"
            done
        done
        ;;
    all)
        prepare_datasets
        run_all_full
        run_all_fewshot
        ;;
    AG_NEWS)
        run_full "AG_NEWS" "$DATA_DIR/torchtext"
        ;;
    20News)
        run_full "20News" "$DATA_DIR"
        ;;
    Ohsumed)
        prepare_datasets
        run_full "Ohsumed_single" "$DATA_DIR/Ohsumed"
        ;;
    R8)
        prepare_datasets
        run_full "R8" "$DATA_DIR/R8"
        ;;
    R52)
        prepare_datasets
        run_full "R52" "$DATA_DIR/R52"
        ;;
    Kinnews)
        prepare_datasets
        run_full "kinnews" "$DATA_DIR"
        ;;
    Kirnews)
        prepare_datasets
        run_full "kirnews" "$DATA_DIR"
        ;;
    Swahili)
        prepare_datasets
        run_full "swahili" "$DATA_DIR"
        ;;
    Filipino)
        prepare_datasets
        run_full "filipino" "$DATA_DIR/filipino"
        ;;
    DBpedia)
        run_large_full_chunked "DBpedia" "$DATA_DIR/hf_custom/DBpedia"
        ;;
    SogouNews)
        run_large_full_chunked "SogouNews" "$DATA_DIR/hf_custom/SogouNews"
        ;;
    YahooAnswers)
        run_large_full_chunked "YahooAnswers" "$DATA_DIR/hf_custom/YahooAnswers"
        ;;
    large_full)
        run_large_full_chunked "DBpedia" "$DATA_DIR/hf_custom/DBpedia"
        run_large_full_chunked "SogouNews" "$DATA_DIR/hf_custom/SogouNews"
        run_large_full_chunked "YahooAnswers" "$DATA_DIR/hf_custom/YahooAnswers"
        ;;
    *)
        echo "Mode inconnu : $MODE" >&2
        echo "Modes : prepare, full, fewshot, fewshot_dbpedia, fewshot_sogou, all,"
        echo "        AG_NEWS, 20News, Ohsumed, R8, R52, kinnews, kirnews, swahili,"
        echo "        filipino, DBpedia, SogouNews, YahooAnswers, large_full" >&2
        exit 1
        ;;
esac

echo
echo "=========================================="
echo "       REPRODUCTION FINISHED"
echo "=========================================="