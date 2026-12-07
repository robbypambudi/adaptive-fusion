.PHONY: setup test lint data router-dev router-test data-full router-dev-full router-test-full \
	data-clothing router-dev-clothing router-test-clothing \
	data-electronics router-dev-electronics router-test-electronics

DATA_CONFIG ?= configs/data/appliances_zip1000.yaml
EXP_CONFIG ?= configs/experiments/gmm_router.yaml
ZIP ?= $(firstword $(wildcard datasets/amazon_review_2023-*.zip))

setup:  ## Install paket + dependensi dev
	python -m pip install -e ".[dev]"

test:   ## Jalankan semua tes
	python -m pytest -q

lint:   ## Cek gaya kode
	python -m ruff check .

data:   ## Ekstrak artefak notebook dari zip ke data/raw + buat split
	python -m adaptive_fusion.data.amazon --config $(DATA_CONFIG) $(if $(ZIP),--extract-zip "$(ZIP)")

router-dev:   ## GMM router T3–T6 (train/val saja, semua seed)
	python -m adaptive_fusion.experiments.gmm_router dev --config $(EXP_CONFIG)

router-test:  ## GMM router T7 + rekap (menyentuh TEST; jalankan sekali setelah inspeksi lolos)
	python -m adaptive_fusion.experiments.gmm_router test --config $(EXP_CONFIG)
	python -m adaptive_fusion.experiments.gmm_router summary --config $(EXP_CONFIG)

data-full:   ## Dataset penuh: semua review bergambar → unduh gambar + encode (butuh GPU & internet)
	python scripts/build_full_features.py --zip "$(ZIP)" --out data/raw/amazon_review_2023_full
	python -m adaptive_fusion.data.amazon --config configs/data/appliances_full.yaml

router-dev-full:   ## GMM router T3–T6 pada dataset penuh (train/val saja)
	$(MAKE) router-dev EXP_CONFIG=configs/experiments/gmm_router_full.yaml

router-test-full:  ## T7 + rekap pada dataset penuh (menyentuh TEST; sekali, setelah inspeksi lolos)
	$(MAKE) router-test EXP_CONFIG=configs/experiments/gmm_router_full.yaml

CLOTHING_JSONL ?= datasets/amazon_2023_raw/Clothing_Shoes_and_Jewelry.jsonl
# SHA256 LFS file di HF (header x-linked-etag), revisi saat diunduh 2026-11-25
CLOTHING_SHA256 ?= 150eb2a9e88f61cd5a89c5337cde437dc71308c47f22899a72d9e1dad60b7356

data-clothing:   ## Clothing_Shoes_and_Jewelry: sampel acak 84.949 review bergambar → unduh + encode
	python scripts/build_full_features.py --jsonl "$(CLOTHING_JSONL)" \
		--category Clothing_Shoes_and_Jewelry --prefix clothing --sample-n 84949 --sample-seed 42 \
		--expected-sha256 $(CLOTHING_SHA256) \
		--out data/raw/amazon_review_2023_clothing_85k
	python -m adaptive_fusion.data.amazon --config configs/data/clothing_85k.yaml

router-dev-clothing:   ## GMM router T3–T6 pada Clothing (train/val saja)
	$(MAKE) router-dev EXP_CONFIG=configs/experiments/gmm_router_clothing.yaml

router-test-clothing:  ## T7 + rekap pada Clothing (menyentuh TEST; sekali, setelah inspeksi lolos)
	$(MAKE) router-test EXP_CONFIG=configs/experiments/gmm_router_clothing.yaml

ELECTRONICS_JSONL ?= datasets/amazon_2023_raw/Electronics.jsonl
# SHA256 LFS file di HF (header x-linked-etag), revisi 2b6d039e, diunduh 2026-11-26
ELECTRONICS_SHA256 ?= bf11cf9c94c23ead7d3ffb174d18231fad8fcd76e72ad167f538a5599a38de8e

data-electronics:   ## Electronics: sampel acak 84.949 review bergambar → unduh + encode
	python scripts/build_full_features.py --jsonl "$(ELECTRONICS_JSONL)" \
		--category Electronics --prefix electronics --sample-n 84949 --sample-seed 42 \
		--expected-sha256 $(ELECTRONICS_SHA256) \
		--out data/raw/amazon_review_2023_electronics_85k
	python -m adaptive_fusion.data.amazon --config configs/data/electronics_85k.yaml

router-dev-electronics:   ## GMM router T3–T6 pada Electronics (train/val saja)
	$(MAKE) router-dev EXP_CONFIG=configs/experiments/gmm_router_electronics.yaml

router-test-electronics:  ## T7 + rekap pada Electronics (menyentuh TEST; sekali, setelah inspeksi lolos)
	$(MAKE) router-test EXP_CONFIG=configs/experiments/gmm_router_electronics.yaml
