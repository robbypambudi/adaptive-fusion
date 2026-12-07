#!/usr/bin/env bash
# Pilot screening v2 (docs/rencana-riset-lanjutan.md §5) + analisis ukuran encoder. Log di logs/.
set -u
cd "$(dirname "$0")/.."
export PATH=$PWD/.venv/bin:$PATH
build() {  # prefix file root level
  sha=$(grep "meta_$2.jsonl" logs/meta_sha.txt | cut -d' ' -f2)
  [ -n "$sha" ] || { echo "SHA kosong untuk $2"; exit 1; }
  python scripts/build_product_dataset.py --meta datasets/amazon_2023_raw/meta_$2.jsonl \
    --expected-sha256 "$sha" --prefix $1 --out data/raw/amazon_2023_meta_$1_pilot2 --root "$3" \
    --level $4 --min-share 0.01 --max-classes 20 --sample-n 12000 --sample-seed 7 2>&1 \
    | grep -v "Loading\|Warning" | tail -3
}
build toys Toys_and_Games "Toys & Games" 1
build home Home_and_Kitchen "Home & Kitchen" 1
build sports Sports_and_Outdoors "Sports & Outdoors" 2
for k in toys home sports; do
  echo "== $k $(date)"
  python -m adaptive_fusion.experiments.gmm_router dev --config configs/experiments/pilot_$k.yaml 2>&1 | grep -v "it/s\]\|Warning\|warn"
  python scripts/diagnosis.py --config configs/experiments/pilot_$k.yaml --parts data,embedding,probe,router 2>&1 | grep -v "Warning\|warn"
done
echo "== encoder_size $(date)"
python scripts/encoder_size.py --config configs/experiments/gmm_router_electronics.yaml 2>&1 | grep -v "Loading\|Warning\|warn"
echo "SELESAI $(date)"
