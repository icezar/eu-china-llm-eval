#!/usr/bin/env bash
# Download the 24 EU-MMLU CSVs (release v1.1, MIT licence) from Hugging Face into data/eu_mmlu/.
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p data/eu_mmlu
for l in BG_BG CS_CZ DA_DK DE_DE EL_GR EN_GB ES_ES ET_EE FI_FI FR_FR GA_IE HR_HR HU_HU IT_IT LT_LT LV_LV MT_MT NL_NL PL_PL PT_PT RO_RO SK_SK SL_SI SV_SE; do
  curl -fsSL -o "data/eu_mmlu/eu_mmlu_$l.csv" "https://huggingface.co/datasets/EC-DGT-AI/EU-MMLU/resolve/main/csv_files/release_v1.1/eu_mmlu_$l.csv"
done
ls data/eu_mmlu | wc -l
