#!/bin/bash
#SBATCH --job-name=layer-sweep
#SBATCH --account=AIFAC_S07_154
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x-%A_%a.log
#SBATCH --error=logs/%x-%A_%a.err
#
# Per-layer K=1 / all-wide / all-deep interventions (layer_sweep.py) on the checkpoints behind
# Table 4, one array task each (16 layers x 3 interventions + learned + profile). Resumable.
#
#   sbatch --array=0-17 scripts/analysis/revision_analysis/run_layer_sweep.sh
#   MODE=test sbatch --qos=boost_qos_dbg --time=00:30:00 --array=7 scripts/analysis/revision_analysis/run_layer_sweep.sh
set -u
REPO_DIR="/leonardo_work/AIFAC_S07_154/mfrey/modalities"
cd "${REPO_DIR}"
source .venv/bin/activate
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"

BASE_DIR="/leonardo_scratch/large/userexternal/mfrey000/experiments_emnlp"
# Same order as run_review_ablations.sh.
NAMES=(80M_alpha25_K2 80M_alpha50_K2 80M_alpha75_K2 80M_alpha25_K3 80M_alpha50_K3 80M_alpha75_K3
       80M_alpha25_K4 80M_alpha50_K4 80M_alpha75_K4 160M_alpha25_K2 160M_alpha50_K2 160M_alpha75_K2
       160M_alpha25_K3 160M_alpha50_K3 160M_alpha75_K3 160M_alpha25_K4 160M_alpha50_K4 160M_alpha75_K4)
DIRS=(2026-05-18__13-49-25_46661c3a0490b08d 2026-05-13__02-05-13_fa51525556e2cd3b 2026-05-18__19-28-55_0d6659323c9236d8
      2026-05-18__12-12-23_207cde6cd1273411 2026-05-13__02-21-25_03070170b2aa73fa 2026-05-18__19-28-58_635662eb51947f62
      2026-05-18__23-27-56_3af89f56dea89107 2026-05-13__05-25-03_e3f7d3d2ad461681 2026-05-18__19-28-56_159b57f1f3f20442
      2026-05-18__12-12-23_59f7fd9274a1eb2c 2026-05-12__06-09-41_7254f5ea8908ea68 2026-05-18__19-28-56_7d6f149ca64eea51
      2026-05-18__12-12-23_2b5348bcf89b949f 2026-05-14__08-07-59_50122419e575e16d 2026-05-18__19-28-59_b5263d4c7baf76af
      2026-05-18__12-12-23_355c95b231e4474c 2026-05-12__06-22-54_3719e6b84f11c9c1 2026-05-18__19-28-56_55916ccdd76d9adc)

i="${SLURM_ARRAY_TASK_ID}"
NAME="${NAMES[$i]}"
CKPT=$(ls -d "${BASE_DIR}/${DIRS[$i]}"/eid_*-seen_steps_18360-*/hf_checkpoint | head -n 1)
DIAG="${CKPT}/paloma_diagnostics"
[ -f "${DIAG}/paloma_gsm8k.parquet" ] || { echo "no cached diagnostics for ${NAME}; skipping"; exit 0; }
echo "model ${NAME}: ${CKPT}"
SW="scripts/analysis/revision_analysis/layer_sweep.py"

if [ "${MODE:-full}" = "test" ]; then
    python - "${CKPT}" "${DIAG}" <<'EOF'
import sys
sys.path.insert(0, "scripts/analysis/revision_analysis")
import torch
import layer_sweep as LS
from transformers import AutoModelForCausalLM
ckpt, diag = sys.argv[1], sys.argv[2]
m = AutoModelForCausalLM.from_pretrained(ckpt, trust_remote_code=True).to("cuda").eval()
srcs = LS.sources(diag, {"gsm8k", "wikitext_103"})
base = LS.evaluate(m, srcs, 3, "cuda")
blocks = LS.blocks_of(m)
for kind in LS.KINDS:
    LS.apply(blocks[5], kind)
    changed = LS.evaluate(m, srcs, 3, "cuda")
    LS.restore(blocks[5], kind)
    back = LS.evaluate(m, srcs, 3, "cuda")
    for s in base:
        d = changed[s]["mean_loss"] - base[s]["mean_loss"]
        r = back[s]["mean_loss"] - base[s]["mean_loss"]
        print(f"{kind:4s} {s:12s} dloss={d:+.4f} after_restore={r:+.2e}")
        assert abs(r) < 1e-6, "restore is not exact"
        assert abs(d) > 1e-5, "intervention had no effect"
print("apply/restore OK")
EOF
    python "${SW}" --ckpt "${CKPT}" --paloma-dir "${DIAG}" --max-chunks 3 --layers 0 15 \
        --out "/leonardo_scratch/large/userexternal/mfrey000/tmp/layer_sweep_test_${NAME}.json"
    exit $?
fi

python "${SW}" --ckpt "${CKPT}" --paloma-dir "${DIAG}" \
    --out "scripts/analysis/revision_analysis/results_layers/${NAME}.json"
