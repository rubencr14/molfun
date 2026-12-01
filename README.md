# Molfun — Fine-Tuning & Modular Architecture for Molecular ML

![Molfun Banner](./docs/assets/images/home.png)

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](#installation)
[![CUDA](https://img.shields.io/badge/CUDA-12%2B-green.svg)](#installation)

**Molfun** is a Python framework and CLI for fine-tuning OpenFold and SimpleFold-100M, training protein property predictors, and building custom structure models. The [quick start](#quick-start) runs a sequence regression recipe on CPU. The [SimpleFold guide](docs/setup/molfun-sf.md) covers the generative kinase pilot on GPU.

---

## What problem does Molfun solve?

Pre-trained protein models like AlphaFold2 contain enormous amounts of structural knowledge, but using them for **specific scientific tasks** (predicting binding affinity, classifying protein families, scoring docking poses) requires fine-tuning — and doing it well is surprisingly hard.

You need to decide **what to freeze**, **how to inject trainable parameters**, **which learning rate schedule** to use, and how to avoid catastrophic forgetting on a small dataset. You also need proper EMA, gradient accumulation, and early stopping to get stable results. And if you want to experiment with new architectural ideas — a different attention mechanism, a diffusion-based structure module — you shouldn't have to rewrite the training loop.

Molfun handles all of this:

```python
from molfun.models.structure import MolfunStructureModel
from molfun.training import LoRAFinetune

model = MolfunStructureModel.from_pretrained(
    "openfold", device="cuda", head="affinity", head_config={"single_dim": 384},
)

strategy = LoRAFinetune(rank=8, lr_lora=1e-4, lr_head=1e-3, ema_decay=0.999)
history = model.fit(train_loader, val_loader, strategy=strategy, epochs=30)
```

Or build entirely custom architectures from modular components:

```python
from molfun.modules.builder import ModelBuilder

model = ModelBuilder(
    embedder="input", block="pairformer", structure_module="ipa",
    n_blocks=24,
    block_config={"d_single": 256, "d_pair": 128, "attention_cls": "flash"},
).build()
```

---

## Core Capabilities

### 1. Model Fine-Tuning

The fine-tuning framework is the heart of Molfun. It is designed around **strategy classes** that encapsulate all the complexity of adapting a large pre-trained model to a downstream task.

| Strategy | What trains | Example |
|----------|-------------|---------|
| Head-only | A trainable prediction head on frozen representations | OpenFold affinity regression |
| LoRA | Low-rank adapters and any trainable head parameters | OpenFold structure fine-tuning or the SimpleFold kinase pilot |
| Partial | Selected trunk blocks and configured task modules | OpenFold GPCR recipe |
| Full | The trainable trunk and task head | SimpleFold-100M pilot with frozen ESM2-3B conditioning |

Every strategy includes **warmup scheduling**, **cosine/linear LR decay**, **EMA** (exponential moving average for stable inference on small datasets), **gradient accumulation** (to simulate large batches on a single GPU), **gradient clipping**, **mixed precision**, and **early stopping**.

The model wrapper (`MolfunStructureModel`) is backend-agnostic. It supports OpenFold and SimpleFold. Additional backends can implement the adapter interface.

### 2. Modular Architecture

Molfun's `molfun.modules` package provides a **plug-and-play system** for protein ML research. Every major component has an abstract base class, a registry, and multiple built-in implementations:

| Component | Registry | Built-in implementations |
|-----------|----------|-------------------------|
| **Attention** | `ATTENTION_REGISTRY` | `standard`, `flash`, `linear`, `gated` |
| **Block** | `BLOCK_REGISTRY` | `evoformer`, `pairformer`, `simple_transformer` |
| **Structure Module** | `STRUCTURE_MODULE_REGISTRY` | `ipa`, `diffusion` |
| **Embedder** | `EMBEDDER_REGISTRY` | `input` (AF2-style), `esm` (ESM-2 LM) |

Three workflows are supported:

- **Registry lookup** — build components by name and wire them together
- **Module swapping** — patch components inside pre-trained models at runtime without losing weights
- **Model building** — compose custom architectures declaratively with `ModelBuilder`

```python
from molfun.models.structure import MolfunStructureModel
from molfun.modules.builder import ModelBuilder
built = ModelBuilder(
    embedder="input",
    block="pairformer",
    block_config={"d_single": 256, "d_pair": 128, "attention_cls": "flash"},
    n_blocks=24,
    structure_module="ipa",
).build()
model = MolfunStructureModel.from_custom(built, head="affinity",
                                          head_config={"single_dim": 256})
```

See [docs/modules.md](docs/modules.md) for the full modular architecture guide with tutorials and examples.

### 3. GPU Kernels

Molfun provides Triton GPU kernels for geometric primitives that molecular ML pipelines depend on:

| Kernel | Speedup vs CPU | Notes |
|--------|---------------|-------|
| **Batch RMSD** (Kabsch) | 800x vs MDAnalysis, 20x vs MDTraj | Full superposition alignment |
| **Contact Maps** (bit-packed) | 45x vs MDAnalysis, 36x vs MDTraj | 8x less memory than boolean matrices |
| **Pairwise Distances** | GPU-native | Foundation for contact maps and graph construction |

Additional Triton kernels for model internals: fused LayerNorm, GELU, fused linear+bias+residual.

### 4. Pluggable Loss Registry

Losses are first-class objects registered by name and fully decoupled from heads and training strategies.

```python
from molfun.losses import LOSS_REGISTRY

# Use a built-in loss:
loss_fn = LOSS_REGISTRY["huber"]()
result  = loss_fn(preds, targets)   # {"affinity_loss": tensor}

# Register a custom loss and use it immediately in training:
from molfun.losses import LossFunction

@LOSS_REGISTRY.register("tmscore")
class TMScoreLoss(LossFunction):
    def forward(self, preds, targets=None, batch=None): ...

strategy = LoRAFinetune(rank=8, loss_fn="tmscore")
```

Built-in losses: `mse`, `mae`, `huber`, `pearson` (affinity) · `openfold` (FAPE + auxiliary structure losses).

### 5. Data Pipeline

A complete data pipeline for protein fine-tuning tasks:

- **PDBFetcher** — download structures from RCSB
- **AffinityFetcher** — parse PDBbind index files or CSV datasets
- **MSAProvider** — generate or load pre-computed MSAs (single-sequence, A3M, or MMseqs2)
- **OpenFoldFeaturizer** — convert PDB/mmCIF files to full OpenFold feature dicts (including ground truth coordinates for structure fine-tuning)
- **StructureDataset / AffinityDataset** — PyTorch datasets with on-the-fly or pre-computed features
- **DataSplitter** — random, temporal, sequence-identity, or family-based splits

### 6. MD Analysis

The `molfun.analysis` module provides a GPU-accelerated interface for molecular dynamics trajectory analysis. It loads trajectories (DCD, XTC, etc.), transfers coordinates to GPU, and runs all analysis with Triton kernels.

---

## Supported Models

| Model | Status | Adapter |
|-------|--------|---------|
| **OpenFold** (AlphaFold2) | Fully supported | `OpenFoldAdapter` |
| **SimpleFold-100M** | Generative full-trunk and LoRA fine-tuning, sequence sampling | `SimpleFoldAdapter` |
| ESMFold | Planned | — |
| Protenix | Planned | — |
| DiffDock / ML Docking | Planned | — |

Adding a new model requires implementing `BaseAdapter` (forward, freeze/unfreeze, PEFT targets) — typically ~100 lines.

---

## Architecture

```
molfun/
├── models/          # MolfunStructureModel — unified model wrapper
├── adapters/        # Shared adapter interface
├── backends/        # OpenFold and SimpleFold adapters and input processing
├── modules/         # Pluggable components for research
│   ├── attention/   #   Standard, Flash, Linear, Gated attention
│   ├── blocks/      #   Evoformer, Pairformer, SimpleTransformer
│   ├── structure_module/  # IPA, Diffusion
│   ├── embedders/   #   Input (AF2-style), ESM (ESM-2 LM)
│   ├── registry.py  #   Generic module registry
│   ├── swapper.py   #   Runtime module replacement
│   └── builder.py   #   Declarative model composition
├── training/        # Fine-tuning strategies (HeadOnly, LoRA, Partial, Full)
├── heads/           # Task heads (AffinityHead, StructureLossHead, ...)
├── losses/          # Loss registry: mse, mae, huber, pearson, openfold
├── helpers/         # Shared utilities: EMA, scheduler, batch helpers
├── ml/              # Sequence estimators and property heads
├── data/            # Datasets, data sources, splits, MSA handling
├── kernels/         # Triton GPU kernels (RMSD, contact maps, distances, ...)
├── analysis/        # MD trajectory analysis (GPU-accelerated)
└── cli/             # CLI entry points for recipes, fine-tuning and evaluation

docs/                # Guides (docs/openfold/run.md)
tests/               # Unit + GPU integration tests
```

---

## Quick Start

### Installation

From a Python 3.10+ environment, install the ML dependencies for the supervised recipes:

```bash
git clone https://github.com/rubencr14/molfun.git
cd molfun
python -m pip install -e ".[ml]"
molfun info
```

### Run a first recipe on CPU

Save the following as `measurements.csv`. The sequences and values are synthetic examples for checking the workflow.

```csv
sequence,kd_nm
ACDEFG,10
MKVLTA,20
GASVLI,30
YFWTQL,40
PEPTID,50
NQSTAC,60
```

```bash
molfun run recipes/affinity_rf.yaml --data measurements.csv --check-data
molfun run recipes/affinity_rf.yaml --data measurements.csv
```

The check reports six valid rows and six distinct proteins. Training saves the estimator to `runs/affinity_rf/model.joblib`. You can load the same model in Python:

```python
from molfun.ml import load_model

model = load_model("runs/affinity_rf/model.joblib")
predictions = model.predict(["ACDFVL"])
```

For structure training, install the relevant backend and weights using the [OpenFold instructions](docs/openfold/run.md) or the [SimpleFold environment guide](docs/setup/molfun-sf.md).

### YAML recipes

Run any of the five pipeline recipes below with `molfun run recipes/<name>.yaml`. Add `--dry-run` to inspect its steps.
Paths to CSVs, structures and outputs are relative to the working directory.

| Recipe | Inputs | Task |
|--------|--------|------|
| `affinity_rf.yaml` | `data/affinity_labels.csv` with `sequence,kd_nm` | Random forest regression |
| `family_classifier_svm.yaml` | `data/protein_families.csv` with `sequence,family` | SVM classification |
| `stability_head.yaml` | `data/stability_labels.csv` with `pdb_id,delta_g` and matching `data/stability/<pdb_id>.cif` files | Train an MLP on frozen OpenFold embeddings and evaluate held-out structures |
| `kinase_finetune.yaml` | RCSB human kinase structures and OpenFold weights | LoRA structure fine-tuning |
| `gpcr_quick.yaml` | RCSB GPCR structures and OpenFold weights | Partial structure fine-tuning |

The SimpleFold kinase pilot has a dedicated runner. After preparing its records and split, run
`python -m molfun.families.kinase.pilot --recipe recipes/kinase_pilot_lora.yaml train`
for LoRA, or select `recipes/kinase_pilot.yaml` for full-trunk training.
See the [SimpleFold setup guide](docs/setup/molfun-sf.md).

#### Use your own measurements

The three supervised recipes accept CSV or TSV. Each row represents one measurement.
For stability, point the recipe at your table, target column and directory of structures.
Run the same command without `--check-data` to train.

```bash
molfun run recipes/stability_head.yaml --data ensayos.csv \
  --id-col estructura --target-col dg_medido --structures ./modelos --check-data
```

The reader matches IDs to PDB or mmCIF filenames in the directory. For files in
multiple directories, include a `structure_path` column with paths relative to
the table, or pass its name with `--structure-path-col`. For sequence recipes
use `--sequence-col` and `--target-col`.

Validation checks the columns, labels and required sequences or structure files
before training. It reports row numbers for invalid records and checks that the
requested holdout is possible. Rows sharing a supplied protein ID, sequence or
resolved file stay together in the train/test split. Each measurement keeps its
own label.

```python
from molfun.data.datasets import PropertyDataset
from molfun.ml import PropertyHead

data = PropertyDataset.from_csv(
    "ensayos.csv", input_kind="structure", pdb_id_col="estructura",
    target_col="dg_medido", pdb_dir="./modelos",
)
train, test = data.split(test_frac=0.2, seed=42)
head = PropertyHead(head_type="linear", device="cuda").fit(train)
predictions = head.predict(pdb_paths=test.pdb_paths)
```

With precomputed embeddings, use `head.fit(embeddings=X_train, y=y_train)`.

### Fine-Tune on Protein Structures (no labels needed)

Fine-tune OpenFold directly on PDB coordinates using FAPE loss — no affinity labels required:

```bash
molfun structure data/pdbs/ --strategy lora --epochs 20 --lr 2e-4
```

Or programmatically:

```python
from molfun.models.structure import MolfunStructureModel
from molfun.training import LoRAFinetune

model = MolfunStructureModel.from_pretrained("openfold", device="cuda", head="structure")
strategy = LoRAFinetune(rank=8, lr_lora=2e-4, ema_decay=0.999)
history = model.fit(train_loader, val_loader, strategy=strategy, epochs=20)
```

### Fine-Tune on Binding Affinity

```bash
molfun affinity data/pdbs/ --data data/pdbbind.csv --strategy lora --epochs 30
```

Or programmatically:

```python
from molfun.models.structure import MolfunStructureModel
from molfun.training import LoRAFinetune

model = MolfunStructureModel.from_pretrained(
    "openfold", device="cuda", head="affinity", head_config={"single_dim": 384},
)
strategy = LoRAFinetune(rank=8, lr_lora=1e-4, lr_head=1e-3, ema_decay=0.999)
history = model.fit(train_loader, val_loader, strategy=strategy, epochs=30)
```

See [docs/openfold/run.md](docs/openfold/run.md) for the full production guide with hyperparameter recommendations, strategy selection, and deployment instructions.

---

## Performance

### GPU Kernels

Tested on NVIDIA RTX 5090, CUDA 12.8, PyTorch 2.x.

**RMSD with Kabsch alignment** (2501 frames, 3891 atoms):

| Method | Time | vs Molfun |
|--------|------|-----------|
| **Molfun (Triton)** | **0.71 ms** | — |
| PyTorch GPU | 2.21 ms | 3.1x slower |
| MDTraj (C/Cython) | 14.69 ms | 21x slower |
| MDAnalysis | 565.98 ms | 800x slower |

**Contact Maps** (2501 frames, 254 Cα atoms, 8.0 Å cutoff):

| Method | Time | vs Molfun |
|--------|------|-----------|
| **Molfun (Triton)** | **66 ms** | — |
| PyTorch GPU | 71 ms | 1.1x slower |
| MDTraj | 2,432 ms | 37x slower |
| MDAnalysis | 3,163 ms | 48x slower |

### Fine-Tuning

All four strategies verified with gradient flow tests on real OpenFold (93M params) with pre-trained weights. LoRA fine-tuning of OpenFold takes ~5 seconds per epoch on synthetic data (seq_len=32) on a single GPU.

---

## Tests

GitHub Actions runs Ruff and the CPU suite on Ubuntu with Python 3.10, 3.11 and 3.12. On 3.12 it also collects coverage. The build job checks the distributions, installs the wheel and runs `molfun info`. [CI workflow](.github/workflows/ci.yml)

To run the same pytest selection locally:

```bash
python -m pip install -e ".[dev,ml]"
python -m pytest --ignore=tests/kernels --ignore=tests/agents -q
```

The CPU jobs exercise the CLI, data validation, splits, checkpoints, kinase metrics, and the random forest and SVM recipes. GitHub-hosted CI skips tests that need CUDA, backend installations or cached weights. For the three OpenFold recipe runs on an NVIDIA GPU, prepare the [smoke-test fixtures](tests/README.md#small-recipe-checks) and run:

```bash
MOLFUN_SMOKE_CACHE=/path/to/fixtures MOLFUN_SMOKE_DEVICE=cuda python -m pytest -q tests/smoke/test_recipes.py
```

The [SimpleFold-100M GPU test](tests/backends/test_simplefold_real.py) checks loading the released weights. The full-trunk and LoRA training runs use the dedicated kinase pilot described above.

## License

Apache 2.0 — see [LICENSE](./LICENSE).

## Citation

```bibtex
@software{molfun,
  title  = {Molfun: Fine-Tuning \& Modular Architecture for Molecular ML},
  author = {Rubén Cañadas},
  year   = {2026},
  url    = {https://github.com/rubencr14/molfun/}
}
```
