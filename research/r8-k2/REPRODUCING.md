# Reproducing & Verifying R8-K2

This guide separates verification and a high-level reproduction overview into three levels so readers can verify code integrity and reported summary numbers without downloading datasets or retraining checkpoints, and follow the reproduction overview on an NVIDIA GPU.

## Level 1: Self-Contained Smoke Test & CUDA Build Verification (No Datasets or Weights Required)

These tests run directly on the files in this directory and require no external downloads or trained checkpoints.

### 1.1 CPU Model Smoke Test (`PyTorch`)

Verifies standalone imports, exact parameter counts (`R8-K2-Full`: `4,511,046`, `T_std_eq`: `4,506,912`), output shapes (`[1, 8, 2, 4096]` and `[1, 8, 4096]`), and finite outputs on synthetic inputs:

```bash
python3 research/r8-k2/tests/test_r8k2_smoke.py
```

### 1.2 CUDA / C++20 Build Verification (`nvcc` + `g++`)

Compiles the four core native targets (`084/train_r8k2_084.cu`, `084/train_tstd_084.cu`, `085/engine_gate3_085.cu`, and `086/grams_n.cpp`) into a temporary directory and cleans up on exit:

```bash
bash research/r8-k2/tests/test_cuda_compile.sh
```

By default, the script targets `CUDA_ARCH=sm_61` (Tesla P40) with `-std=c++20 -O3`. To test compilation for another GPU architecture, override `CUDA_ARCH` (for example, `CUDA_ARCH=sm_80 bash research/r8-k2/tests/test_cuda_compile.sh`).

## Level 2: Aggregated Result Integrity Verification

Verifies the headline metrics reported in [README.md](README.md) and Paper 2 against the aggregated JSON logs under [results/](results/) (`summary_084.json`, `summary_085.json`, `summary_086.json`, `summary_087.json`):

```bash
python3 research/r8-k2/tests/test_results_integrity.py
```

You can also verify SHA-256 checksums of every file in `research/r8-k2/` against [MANIFEST.json](MANIFEST.json):

```bash
python3 -c '
import hashlib, json
from pathlib import Path
root = Path("research/r8-k2")
m = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))
for e in m["files"]:
    p = e["path"]
    h = hashlib.sha256((root / p).read_bytes()).hexdigest()
    assert h == e["sha256"], f"Mismatch: {p}"
n = len(m["files"])
print(f"[PASS] Verified {n} files against MANIFEST.json")
'
```

## Level 3: Reproduction Overview (NVIDIA GPU + Upstream Datasets)

This section provides a reproduction overview rather than a turn-key one-command pipeline. Running the full pipeline requires an NVIDIA GPU (originally run on Tesla P40, CUDA 12.9 `sm_61`), Python 3 with PyTorch and `datasets` / Hugging Face access, `nvcc` / `g++`, and locally staged upstream corpora, compiled binaries, and regenerated probability tables.

### 3.1 Download Upstream Datasets & Build Corpora

Raw corpora and trained BPE artifacts are not redistributed here (see [LIMITATIONS.md](LIMITATIONS.md)).

1. **Primary Japanese Wikipedia corpus (Exp. 068):**
   - Upstream source: `wikimedia/wikipedia`, configuration `20231101.ja` (shard 0, top 45,000 candidate articles; splits: `11,396` `train_main`, `918` `train_sel`, `320` `dev`, `954` `sealed_test`).
   - Build script: [experiments/068/build.py](experiments/068/build.py) (requires compiling [experiments/068/grams.cpp](experiments/068/grams.cpp) into `grams.so` for 13-gram decontamination and uses [experiments/068/codec.py](experiments/068/codec.py) for `V = 4,096` BPE). Note that `build.py` expects an unbundled `raw_wiki/SOURCE_META.json` metadata file and its referenced gzip-compressed JSONL article dump (`extracted_file`) prepared from the upstream Wikipedia shard.
2. **Cross-domain corpora (Exp. 086):**
   - English Wikipedia: `wikimedia/wikipedia`, configuration `20231101.en` (CC-BY-SA-3.0 / GFDL).
   - Python Code: `Nan-Do/code-search-net-python` (Apache-2.0).
   - Build script: [experiments/086/build_corpora_086.py](experiments/086/build_corpora_086.py) (requires compiling [experiments/086/grams_n.cpp](experiments/086/grams_n.cpp) into `grams_n.so`).

### 3.2 Regenerate & Stage the `RandEMA` Hazard Table (Exp. 083)

The 4,096-byte `RandEMA` empirical hazard table used by Exps. 083 and 084 is not redistributed as a binary artifact. To regenerate and stage it:

1. Train the seed-67 Exp. 082 `R8-Full` model on Japanese `train_main` using [experiments/082/train_r8_082.py](experiments/082/train_r8_082.py).
2. Run [experiments/083/build_hazard_083.py](experiments/083/build_hazard_083.py) on the resulting checkpoint and `train_main` split, and place the generated 4,096-byte probability table where the Exp. 083 / 084 runners expect it.
3. Reference SHA-256 prefix of the original 4,096-byte hazard table: `34365c57c50f4cee` (metadata recorded in [experiments/083/rand_hazard_meta.json](experiments/083/rand_hazard_meta.json) and [experiments/084/rand_hazard_meta.json](experiments/084/rand_hazard_meta.json)).

### 3.3 Build Native Binaries, Train & Evaluate Core Experiments

Before running Exps. 083 and 084, compile the corresponding CUDA training binaries (`train_r8_083.cu`, `train_tstd_083.cu`, `train_r8k2_084.cu`, `train_tstd_084.cu`) and stage the regenerated `RandEMA` probability table from Section 3.2.

- **Primary 3-seed Japanese `dev` (Exp. 084):**
  - Training: [experiments/084/train_3seed_084.py](experiments/084/train_3seed_084.py) (compiles and runs `train_r8k2_084.cu` and `train_tstd_084.cu` for seeds `67, 68, 69`).
  - Step-0 parity check: [experiments/084/verify_step0_084.py](experiments/084/verify_step0_084.py).
  - Evaluation: [experiments/084/eval_084.py](experiments/084/eval_084.py).
- **Single-Conversation P40 Inference Benchmark (Exp. 085):**
  - Export weights and config: [experiments/085/export_weights_085.py](experiments/085/export_weights_085.py), [experiments/085/prepare_config_085.py](experiments/085/prepare_config_085.py).
  - Step-0 parity & arithmetic-coding check: [experiments/085/verify_step0_085.py](experiments/085/verify_step0_085.py).
  - ABBA/BAAB speed benchmark: [experiments/085/run_bench_085.py](experiments/085/run_bench_085.py) with `engine_gate3_085.cu`.
- **Cross-Domain Replication (Exp. 086):**
  - Training & evaluation: [experiments/086/train_086.py](experiments/086/train_086.py) and [experiments/086/eval_086.py](experiments/086/eval_086.py).
- **One-Shot `sealed_test` Protocol (Exp. 087):**
  - Freeze `dev` thresholds: [experiments/087/freeze_dev_lambda_087.py](experiments/087/freeze_dev_lambda_087.py) (frozen `dev` thresholds are included in [experiments/087/frozen_lambda_dev_084.json](experiments/087/frozen_lambda_dev_084.json)).
  - Evaluation script: [experiments/087/eval_sealed_087.py](experiments/087/eval_sealed_087.py).
  - **Note on `sealed_test`:** The exact `sealed_test` article split from Exp. 087 is withheld from this public release to prevent one-shot benchmark contamination; public hash commitments are provided in [experiments/087/SEALED_FREEZE_MANIFEST_PUBLIC.sha256](experiments/087/SEALED_FREEZE_MANIFEST_PUBLIC.sha256).
