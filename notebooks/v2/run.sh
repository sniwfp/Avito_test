#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    printf '%s\n' 'Usage: bash run.sh /kaggle/input/your-private-dataset/folder-containing-parquet' >&2
    exit 2
fi
input_directory="$(realpath "$1")"
for input_file in catalog history requests requests_extra; do
    test -r "$input_directory/$input_file.parquet"
done
mkdir -p data artifacts
if [[ ! -d data/raw ]]; then
    ln -s "$input_directory" data/raw
fi
test "$(realpath data/raw)" = "$input_directory"

export PYTHONPATH="src"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=6
export MPLCONFIGDIR="$PWD/artifacts/mpl"
python_executable="${AVITO_PYTHON:-python3}"
"$python_executable" -m avito_i2i.prepare
"$python_executable" -m avito_i2i.build 5 14 100
"$python_executable" -m avito_i2i.build 2 4 500
"$python_executable" cold_labels.py
"$python_executable" reference.py
"$python_executable" gpu_probe.py --device "${AVITO_DEVICE:-GPU}" --iterations "${AVITO_ITERATIONS:-1200}"
if [[ "${AVITO_ATTENTION:-1}" == 1 ]]; then
    attention_device=cuda
    if [[ "${AVITO_DEVICE:-GPU}" == CPU ]]; then
        attention_device=cpu
    fi
    "$python_executable" attention_probe.py --device "$attention_device" --epochs "${AVITO_EPOCHS:-8}"
fi
