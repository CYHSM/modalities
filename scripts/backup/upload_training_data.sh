#!/bin/bash
#SBATCH --job-name=s3-data
#SBATCH --account=AIFAC_S07_154
#SBATCH --partition=lrd_all_serial
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.log
#SBATCH --error=logs/%x-%j.err
#
# Upload the exact training data of the dual-path runs (the 436 .pbin files every janus config
# reads, ~179 GB, plus their .idx files) and the GPT-2 tokenizer to S3, so the runs can be
# reproduced on another cluster:
#
#   <DEST>/tokenized/<subset>/part-XXXXX.pbin   same relative paths as in the configs
#   <DEST>/tokenizer/local_gpt2_tokenizer/
#   <DEST>/data_files.txt                       the file list (order = order in the configs)
#
#   sbatch scripts/backup/upload_training_data.sh fraunhofer:janus-dualpath/training_data
#
# rclone skips files already present, so re-running (or chaining) is safe.
set -uo pipefail
DEST="${1:?usage: upload_training_data.sh <remote:bucket/prefix>}"
REPO="/leonardo_work/AIFAC_S07_154/mfrey/modalities"
TOK_ROOT="/leonardo_scratch/large/userexternal/mfrey000/tokenized"
TOKENIZER="/leonardo_work/AIFAC_S07_154/mfrey/tokenizer/local_gpt2_tokenizer"
TEMPLATE="${REPO}/config_files/janus/l16_sweep/8e7_loops4__dm768_L16_loop4_F80M_ffnD1600_ffnW11392_dual_a50_nocross.yaml"
RCLONE="${HOME}/bin/rclone"
OPTS=(--transfers 8 --checkers 16 --s3-chunk-size 64M --s3-upload-concurrency 4
      --retries 5 --low-level-retries 20 --stats 5m --stats-one-line)
LIST=$(mktemp)
grep -oE "raw_data_path: \S+" "${TEMPLATE}" | awk '{print $2}' | sed "s#${TOK_ROOT}/##" > "${LIST}.pbin"
cp "${LIST}.pbin" "${LIST}"
sed 's/\.pbin$/.idx/' "${LIST}.pbin" | while read -r f; do [ -f "${TOK_ROOT}/${f}" ] && echo "${f}"; done >> "${LIST}"
echo "$(wc -l < "${LIST}.pbin") pbin + $(( $(wc -l < "${LIST}") - $(wc -l < "${LIST}.pbin") )) idx files"
"${RCLONE}" copyto "${LIST}.pbin" "${DEST}/data_files.txt" "${OPTS[@]}"
"${RCLONE}" copy "${TOKENIZER}" "${DEST}/tokenizer/local_gpt2_tokenizer" "${OPTS[@]}"
"${RCLONE}" copy "${TOK_ROOT}" "${DEST}/tokenized" --files-from "${LIST}" "${OPTS[@]}"
rc=$?
echo "END $(date) rc=${rc}"
exit ${rc}
