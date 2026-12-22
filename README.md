# twotower

Two-Tower Self-Supervised Vision Transformer (SSL ViT) architecture for target-conditioned spatial and volumetric identification and physical 3D metrology.

Implemented against the specification in [`docs/Two-Tower SSL ViT Handout (revised).md`](docs/Two-Tower%20SSL%20ViT%20Handout%20%28revised%29.md) (Milestones M0–M7, Sections 4–8).

## Architecture Overview

`twotower` pairs a frozen SSL ViT backbone (DINOv2 / DINOv3 via `timm`) across two towers:

- **Tower 1 (Topological Reminder Tower)**: Encodes 3 tri-planar flats, $N$ rotated macro projections or outer-shell renders (pruned to static length `R_max` with preserved geometry metadata), and—in **Nominal-Prior Mode**—one SSP-averaged matched-plane section per live slice. Macro K/V projections are cached once per part during inference.
- **Tower 2 (Live Stream Tower)**: Encodes native-resolution 2D interior cross-sections padded to static size buckets (`runtime.size_buckets`) and micro-batches (`runtime.slice_batch`), injecting Tower 1 priors via gated cross-attention adapters (`tanh(alpha)`, initialized at `alpha = 0` for exact identity at init).
- **Stage 2 & Stage 3 (CPU Geometry & Metrology)**: Bilinearly upsamples dense probabilities and fixed fp32 cosine retrieval maps, groups coherent 3D candidate ROIs with 26-connectivity, refines native-resolution 4-channel crops with a stride-1 dilated 2D CNN (`receptive_field = 21 px`), snaps sub-pixel contours to raw Canny edges via reciprocal edge matching, and integrates Cavalieri volume, surface area, principal axes, signed delta-to-nominal, and separate in-plane ($\sigma_{xy}$) / through-plane ($\sigma_z$) uncertainties into §7.7 `MeasurementRecord` JSON records.

Supports both **Nominal-Prior Mode** (`mode="nominal"`) and reference-free **Self-Topology Mode** (`mode="self"`), as well as both **Path A** (native 3D volumetric grids) and **Path B** (monotonic time-series 2D sweeps with 1D encoder or 6-DoF SE(3) pose resampling).

## Repository Structure

```text
twotower/
├── pyproject.toml                  # Dependencies & extras: [tpu], [cuda], [mlx], [extra], [dev]
├── docs/
│   └── Two-Tower SSL ViT Handout (revised).md  # Architecture & implementation specification
├── configs/
│   └── default.yaml                # Full §7.8 default configuration schema
├── src/twotower/
│   ├── config.py                   # Pydantic configuration models & load_config()
│   ├── backend/                    # Device isolation (R-BE-1..6)
│   │   ├── device.py               # select_device(), get_torch_device(), build_provenance()
│   │   ├── precision.py            # resolve_dtype(), autocast_context(), fp32 L2/softmax helpers
│   │   ├── runtime.py              # resolve_torch_runtime(): backend, torch.device & dtype together
│   │   └── compile.py              # Persistent XLA/compile cache & maybe_compile()
│   ├── data/                       # CPU ingestion, prior rendering & synthetic phantoms (D-4)
│   │   ├── schema.py               # SliceStack, ViewSet, RegistrationResult, ROI, MeasurementRecord
│   │   ├── path_a.py               # Path A 3D volumetric loader (.npz/.npy & in-memory)
│   │   ├── path_b.py               # Path B monotonic displacement/6-DoF resampling loader
│   │   ├── intensity.py            # 3-window physical intensity map, size buckets & slice batching
│   │   ├── batching.py             # pad_stack() & shared slice micro-batch helpers
│   │   ├── dataset.py              # Part-level split_parts() & .npz dataset loading
│   │   ├── registration.py         # ISO50 marching cubes + PCA + point-to-plane ICP registration
│   │   ├── render_prior.py         # Pure NumPy/SciPy voxelizer, SSP blur, macro/matched & self-topology renderer
│   │   └── synthetic.py            # Procedural phantom generator (box/cylinder/holes + pores/inclusions/surface)
│   ├── model/                      # PyTorch reference modules (D-1, D-3, D-5)
│   │   ├── backbone.py             # FrozenDINOBackbone (DINOv2/DINOv3 via timm) & R-BB-4 license gate
│   │   ├── geometry.py             # FourierFeatures, PriorGeometryMLP (G1), LiveGeometryMLP (G2)
│   │   ├── adapter.py              # GatedCrossAttention (SDPA, fp32 L2/softmax, safe-mask guard)
│   │   ├── tower1.py               # PriorFeatures, prune_macro_tokens, macro/matched encoders, PriorKVProvider
│   │   ├── tower2.py               # extract_prefix() & tower2_forward()
│   │   ├── heads.py                # ClassificationHead & fp32 compute_retrieval_scores()
│   │   ├── refiner.py              # Stride1CNNRefiner (6 dilated blocks, RF=21) & static-bucket crop builder
│   │   ├── checkpoint.py           # save_checkpoint() & load_checkpoint()
│   │   └── twotower.py             # TwoTowerModel, PrefixCache, soft-target focal BCE & refiner BCE+Dice
│   ├── training/
│   │   ├── parts.py                # Frozen Tower 1 feature preparation & training micro-batches
│   │   └── prefix.py               # PrefixStore: content-keyed prefix activation cache
│   ├── retrieval/
│   │   ├── similarity.py           # fp32 unit-vector cosine similarity & squared-L2 identity primitives
│   │   └── memory_bank.py          # Training-free PatchCore/AnomalyDINO-style MemoryBankBaseline + coreset
│   ├── pipeline/
│   │   ├── stage1.py               # Stage 1 dual-tower encoding with static buckets & macro K/V caching
│   │   ├── stage2_grouping.py      # Dense upsampling, optional unseen-anomaly channel, 3D 26-conn grouping
│   │   ├── stage3_metrology.py     # CNN crop refinement, reciprocal edge matching, 3D metrology & status logic
│   │   └── run.py                  # End-to-end run_pipeline() orchestrator (Nominal & Self-Topology modes)
│   ├── metrics/
│   │   ├── detection.py            # patch_auroc(), recall_at_fpr(), evaluate_3d_roi_detection()
│   │   ├── aggregate.py            # mean_std() across seeds
│   │   ├── segmentation.py         # compute_patch_soft_targets(), dice_score(), iou_score()
│   │   └── metrology.py            # evaluate_volume_uncertainty_coverage(), in-plane vs through-plane errors
│   └── mlx_port/                   # Apple Silicon MLX v1 inference port (D-2, M7)
│       ├── export.py               # safetensors weight & architecture metadata export
│       ├── model_mlx.py            # MLX mirror of geometry MLPs, adapters, heads & refiner
│       └── parity.py               # Numerical parity harness vs PyTorch CPU fp32 (T-7, T-8)
├── scripts/
│   ├── train.py                    # Multi-seed part-split training with disk PrefixCache & safetensors export
│   ├── infer.py                    # End-to-end Path A/B inference CLI with R-BB-4 --commercial license gate
│   ├── baseline.py                 # Training-free Memory-Bank baseline evaluation & report (M2 bar)
│   ├── ablate.py                   # M6 N-view sweep & T-12 prior-reliance controls (Markdown + JSON)
│   └── benchmark.py                # Per-backend Stage 1 latency, macro amortization & peak memory profiler
└── tests/
    ├── unit/                       # M0–M5 unit & acceptance tests (T-1..T-6, T-9..T-11)
    ├── parity/                     # Accelerator & MLX parity tests (T-7, T-8)
    └── integration/                # End-to-end pipeline & CLI script tests (including T-12)
```

## Setup & Verification

Requires **Python >= 3.11**.

```bash
pip install -e ".[dev]"
ruff check .
pytest -v
```

On Linux CPU-only machines, install the CPU wheels for PyTorch first. Install `torch` and `torchvision` together:
`timm` needs `torchvision`, and mixing a CPU `torch` with the PyPI `torchvision` fails at import.

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

### Optional Extras

- `.[dev]` — `pytest`, `ruff`
- `.[mlx]` — Apple Silicon MLX inference backend (`mlx>=0.18.0`)
- `.[extra]` — `faiss-cpu`, `open3d`, `connected-components-3d`
- `.[tpu]` — TorchTPU (`torch_tpu`; follow `google-pytorch/torch_tpu` installation instructions)
- `.[cuda]` — CUDA-enabled PyTorch install

## CLI Scripts

All scripts support `--config configs/default.yaml`, `--backend`, and `--no-pretrained` (for offline/synthetic runs):

```bash
# 1. Training-free Memory-Bank Baseline (M2 bar)
python scripts/baseline.py --synthetic --no-pretrained --output outputs/baseline_report.json

# 2. Multi-seed part-split training with disk prefix cache & safetensors checkpoints
python scripts/train.py --synthetic --epochs 3 --no-pretrained --output-dir outputs/train

# 3. End-to-end inference (Nominal or Self-Topology mode; --commercial enforces R-BB-4)
python scripts/infer.py --input path/to/scan.npz --mesh path/to/nominal.stl \
    --mode nominal --output outputs/records.json --commercial

# 4. Prior-reliance controls (T-12) & N-view Pareto sweep (M6)
python scripts/ablate.py --n-views 0 4 8 16 32 --no-pretrained --output-dir outputs/ablations

# 5. Multi-backend Stage 1 latency & peak-memory benchmark (M6)
python scripts/benchmark.py --no-pretrained --output-dir outputs/benchmark
```

> **Commercial License Gate (R-BB-4):** `scripts/infer.py --commercial` refuses DINOv3 backbones unless `legal.dinov3_reviewed: true` is explicitly set in config. DINOv2 backbones (Apache-2.0) pass without additional review.

## Backends & Precision

Auto-selection priority (`twotower.backend.device.select_device`):

1. `tpu` (TorchTPU)
2. `cuda`
3. Apple Silicon: `mlx` for `task="infer"` (when `mlx` is installed), `mps` for `task="train"` or fallback
4. `cpu` (numerical reference, D-6)

Override via `runtime.backend` in YAML or `TWOTOWER_BACKEND=auto|tpu|cuda|mlx|mps|cpu`:

- Requesting an unavailable backend raises `RuntimeError` (no silent fallback).
- `mlx` is inference-only in v1 (D-2); selecting `mlx` with `task="train"` raises `ValueError`.
- Importing `twotower` sets `PYTORCH_ENABLE_MPS_FALLBACK=1` by default if unset.
- Softmax, L2 normalization, and cosine similarity always execute in `float32` even under mixed-precision autocast (R-BE-6).

| Backend | Default Compute Dtype |
| :--- | :--- |
| `tpu` | `bfloat16` |
| `cuda` | `bfloat16` (if supported), else `float16` |
| `mps`, `cpu` | `float32` |

## Acceptance Test Suite (T-1 through T-12)

| ID | Criterion (§7.9) | Test File |
| :--- | :--- | :--- |
| **T-1** | Path A & Path B `SliceStack` schema round-trip and monotonicity rejection | `tests/unit/test_m1_data.py` |
| **T-2** | Cosine / squared-L2 unit-vector identity within `1e-6` in fp32 | `tests/unit/test_m0_bootstrap.py` |
| **T-3** | Adapter identity at `alpha = 0` within `1e-5` vs frozen backbone (R-T2-1) | `tests/unit/test_m3_twotower.py` |
| **T-4** | Static tensor shapes across parts with varying foreground token counts (D-3) | `tests/unit/test_m3_twotower.py` |
| **T-5** | Pruning preserves `(theta, z, u, v, view_type)` with one shared index set | `tests/unit/test_m3_twotower.py` |
| **T-6** | Renderer SSP matched sections correlate with live slices at Pearson `r >= 0.95` | `tests/unit/test_m1_data.py` |
| **T-7** | Backend parity on available accelerators vs CPU fp32 (`mean cosine >= 0.999`) | `tests/parity/test_parity.py` |
| **T-8** | MLX safetensors export metadata & MLX vs CPU fp32 parity (`max abs <= 1e-3`, `cos >= 0.9999`) | `tests/parity/test_parity.py` |
| **T-9** | Synthetic 3D pore recall `>= 0.9` at `<= 1.0` FP/part for `r >= 1 mm` | `tests/unit/test_m4_stage2.py` |
| **T-10** | Volume uncertainty coverage `\|V_pred - V_true\| <= 2 * sigma_V_stat` for `>= 95%` of targets | `tests/unit/test_m5_stage3_metrics.py` |
| **T-11** | All §7.7 status triggers (`accept`, `repeat_capture`, `collect_different_data`) | `tests/unit/test_m5_stage3_metrics.py` |
| **T-12** | `scripts/ablate.py` prior-reliance controls (Full, No-Tower-1, Wrong-Part, Self-Topology) & N-view sweep table/JSON | `tests/integration/test_pipeline_and_scripts.py` |

## License

Apache-2.0 (see `pyproject.toml`). Pretrained backbone weights retain their upstream licenses (Apache-2.0 for DINOv2; custom DINOv3 License for DINOv3).
