<div align="center">

# PC-VLG

### Position-Correlated Vision–Language Graph Alignment for Semi-Supervised Medical Image Segmentation

Official implementation of PC-VLG, accepted at **MICCAI 2026** (Top 9% of submissions).

</div>

## Overview

PC-VLG combines visual and anatomical language priors with position-correlated graph alignment for semi-supervised medical image segmentation. This repository contains the training, evaluation, and data-preparation code for ACDC and FLARE21.

## Repository layout

```text
PC_VLG/
├── configs/
│   ├── acdc/                 # Main ACDC configurations and anatomy concepts
│   ├── flare21/              # Main FLARE21 configuration and concepts
│   └── experiments/          # Ablations and parameter sweeps
├── docs/                     # Implementation notes and third-party notices
├── networks/                 # U-Mamba adapter and licensed MedSAM source
├── pc_vlg/                   # Dataset, graph, model, losses, metrics, and stability
├── scripts/
│   ├── data/                 # Download and preprocessing commands
│   └── queue/                # Sequential GPU job queue
├── tests/                    # Lightweight unit tests
└── tools/                    # Training and evaluation entry points
```

Datasets, pretrained weights, checkpoints, and run outputs are kept outside version control.

## Installation

Use Python 3.8 with a CUDA-compatible PyTorch installation. Install PyTorch and torchvision for your CUDA version, then install the remaining dependencies:

```bash
pip install -r requirements.txt
pip install causal-conv1d==1.2.0.post2 mamba-ssm==2.2.2 --no-build-isolation
```

Mamba requires a compatible CUDA toolkit and compiler. CPU-only environments can run the unit tests; model training requires a CUDA GPU.

## Data and pretrained assets

### FLARE21

Download the official labeled training archives, verify their checksums, and create the fixed patient split:

```bash
python -m scripts.data.download_flare21 --root data/raw/FLARE21
python -m scripts.data.bootstrap flare21 --raw-root data/raw/FLARE21
```

The split contains 260 training, 26 validation, and 75 test cases, generated with seed 1337. Official unlabeled validation images are not used for local metric calculation. See the [official Zenodo record](https://zenodo.org/records/5903672).

### ACDC

Provide the ACDC NIfTI volumes and the existing test-patient list, then prepare the patient-disjoint split:

```bash
python -m scripts.data.bootstrap acdc \
  --raw-root /path/to/ACDC \
  --acdc-test-list /path/to/test.list
```

The expected split contains 75 training, 5 validation, and 20 test patients. The bootstrap command checks patient membership and image-label geometry before writing the manifest.

### Pretrained assets and text banks

```bash
python -m scripts.data.download_assets
python -m scripts.data.prepare_text \
  --knowledge configs/acdc/knowledge.json \
  --pubmed-bert assets/pubmed_bert --out assets/text_acdc --gpu 0 --local-only
python -m scripts.data.prepare_text \
  --knowledge configs/flare21/knowledge.json \
  --pubmed-bert assets/pubmed_bert --out assets/text_flare21 --gpu 0 --local-only
```

MedSAM weights are checked by SHA256. The anatomy concept files are included; the unpublished original author text corpus is not. Text adaptation exports frozen BERT embeddings for the trainable semantic decoder. Model weights are downloaded separately and are not included in this repository.

## Training

For ACDC, train the baseline used by the stability configs, then run the two
stability experiments:

```bash
python -m tools.train --config configs/acdc/acdc.json --gpu 0 --ratio 0.1 --out runs/acdc_label10
python -m tools.train --config configs/acdc/stable10.json --gpu 0 --ratio 0.1 --out runs/acdc_stable_label10
python -m tools.train --config configs/acdc/stable20.json --gpu 0 --ratio 0.2 --out runs/acdc_stable_label20

# FLARE21, 10% and 20% labeled cases
python -m tools.train --config configs/flare21/flare21.json --gpu 0 --ratio 0.1 --out runs/flare21_label10
python -m tools.train --config configs/flare21/flare21.json --gpu 0 --ratio 0.2 --out runs/flare21_label20
```

The configurations expect manifests and pretrained assets at the repository-relative paths shown above. The ACDC stability configs initialize from the corresponding baseline checkpoint. The queue logs test metrics only when `test_every_validation` is enabled; test metrics do not select checkpoints.

To run jobs sequentially on GPU 3, start the queue after preparing the datasets and text banks:

```bash
PY=python bash scripts/queue/launch.sh
```

The queue waits for required inputs and available GPU memory, runs a short model preflight, then starts each experiment. Queue status is written to `runs/queue_gpu3/status.json`; logs are stored under each run directory.

## Evaluation

```bash
python -m tools.evaluate \
  --checkpoint runs/flare21_label10/best_coarse.pt \
  --manifest data/flare21/manifest.json \
  --split test --gpu 0 --out flare21_test.json
```

The evaluator writes aggregate and per-case metrics to JSON. Checkpoint selection uses validation results; test results are for reporting. Metric definitions and implementation details are in [`docs/implementation.md`](docs/implementation.md).

## Citation and licenses

Please cite the PC-VLG paper when using this code. Third-party source licenses and provenance are listed in [`docs/third_party_notices.md`](docs/third_party_notices.md) and [`LICENSES/`](LICENSES/).
