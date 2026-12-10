#!/usr/bin/env bash
# Run locked experiments sequentially on one T4. Resume by retaining completed
# seeds. The validator checks each completed seed before it can be reused.
set -euo pipefail

root=${1:?Pass the directory containing the screening results}
lock="$root/screening/selection.json"
test -s "$lock"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2

run() {
    local phase=$1 name=$2 budget=$3
    shift 3
    local -a seeds=() missing=()
    while [[ $# -gt 0 && $1 != --* ]]; do
        seeds+=("$1")
        shift
    done
    local destination="$root/$name"
    local seed directory
    for seed in "${seeds[@]}"; do
        directory="$destination/seed_$seed"
        if [[ -f "$directory/research_summary.json" ]]; then
            python scripts/check_message_study.py "$directory" --budget "$budget"
        else
            if [[ -d "$directory" ]]; then
                mkdir -p "$root/interrupted"
                mv -- "$directory" "$root/interrupted/${name}_seed_${seed}_$(date +%s)"
            fi
            missing+=("$seed")
        fi
    done
    if [[ ${#missing[@]} -gt 0 ]]; then
        printf 'Starting %s, budget %s, seeds %s\n' "$name" "$budget" "${missing[*]}"
        python -u scripts/run_message_study.py --phase "$phase" --output "$destination" \
            --lock "$lock" --budget "$budget" --seeds "${missing[@]}" "$@"
        for seed in "${missing[@]}"; do
            python scripts/check_message_study.py "$destination/seed_$seed" --budget "$budget"
        done
    fi
}

run final final 65536 42 43 44 45 46
run curve curve_16384 16384 42 43 44
run curve curve_32768 32768 42 43 44
run curve curve_131072 131072 42 43 44
run walk walk_1 32768 42 --set 'data.split.boundaries=[0.35,0.45,0.55]'
run walk walk_2 32768 42 --set 'data.split.boundaries=[0.45,0.55,0.65]'
run walk walk_3 32768 42 --set 'data.split.boundaries=[0.55,0.65,0.75]'
run screening depth_control 16384 42 --models shallow_k2

if [[ ! -s data/raw/handbook/provenance.json ]]; then
    python -u scripts/prepare_handbook.py --output data/raw/handbook
fi
cp data/raw/handbook/provenance.json "$root/handbook_source.json"
run external external 65536 42 43 44 --config configs/message_passing/handbook.yaml
