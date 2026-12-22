# Project Review Handout: Two-Tower Self-Supervised Vision Transformer Architecture for Target-Conditioned Spatial & Volumetric Identification

## 1. Executive Summary
This document specifies a modality-agnostic, target-conditioned computer vision architecture designed to process **high-definition, information-dense spatial and volumetric data** with sub-unit in-plane boundary fidelity (through-plane accuracy bounded by slice thickness) and without exceeding GPU memory limits.

Moving beyond unstructured unsupervised pipelines, the architecture pairs a **Live Stream Tower** with a **Topological Reminder Tower** built around a shared **self-supervised Vision Transformer (SSL ViT) foundation backbone** and inspired by prompt-conditioned two-tower transformers (e.g., 3PT) and flat (non-hierarchical) high-resolution encoders (e.g., SAM / ViTDet). Pre-trained via self-supervised learning on large-scale unlabeled image sets, the backbone provides strong semantic representations out of the box—supporting **classification, target retrieval, and dense semantic correspondence** using lightweight task heads. SSL features are used to *find* targets; all dimensional measurements come from raw signal gradients. By ingesting **either native 3D volumetric grids or sequential time-series 2D scans**, the pipeline performs both direct internal volumetric identification and calibrated multi-view 3D reconstruction using strictly 2D spatial attention kernels.

---

## 2. Core Architectural Logic

Single-stream and unstructured unsupervised models face three bottlenecks on high-density spatial data: pure Convolutional Neural Networks (CNNs) miss long-range global symmetry; monolithic 3D Vision Transformers over $V = DHW / p^3$ voxel tokens incur prohibitive $O(V^2)$ self-attention scaling; and unguided anomaly detectors lack structural context when identifying known target geometries.

This architecture resolves all three constraints through four coordinated mechanisms:

1. **Shared Self-Supervised Foundation Backbone:** Both towers extract dense patch descriptors using one **frozen SSL ViT backbone** pre-trained on large unlabeled image collections. Its patch embeddings support semantic correspondence and part-level retrieval without training a deep backbone from scratch. Because both towers share one frozen backbone, Tower 1 and Tower 2 tokens lie in one embedding space, so cross-tower similarity is meaningful. SSL features are trained to be invariant to crop, scale, and color augmentations; they therefore serve as a **target-identification filter**, never as a measurement source.
2. **Dual-Tower Conditioning via Gated Early Cross-Attention:** Rather than inspecting interior cross-sections blindly, **Tower 1 (Topological Reminder Tower)** encodes tri-planar orthogonal flats, $N$ multi-angle 2D projections of the target signature or outer boundary shell, and (in Nominal-Prior Mode) one matched-plane section per live slice. Every Tower 1 token carries explicit geometry embeddings (view angle $\theta$, slice position $z$, in-view position $(u, v)$); Tower 2 queries carry slice and in-plane position $(z, u, v)$, so identical nominal features at different $(u, v)$ locations stay distinguishable. Lightweight gated cross-attention adapters (gate $\tanh(\alpha)$, $\alpha_0 = 0$, so the frozen backbone starts unchanged) inject these priors into **Tower 2 (Live Stream Tower)** at early-to-mid feature checkpoints—preserving frozen SSL feature stability while isolating target structures and topological deviations early.
3. **Native-Resolution Tokenization with Native Global Attention:** Avoiding hierarchical spatial downsampling (which blurs thin walls, micro-seams, and sub-millimeter edges), Tower 2 tokenizes native-resolution slices at the backbone's fixed patch stride $p$ (14 for DINOv2, 16 for DINOv3) and keeps the frozen backbone's native global self-attention in every layer. Tokens carry context at stride $p$; sub-patch boundary sharpness is restored only by the Stage 3 CNN refiner. Windowed attention is not used: it alters frozen-backbone features, and intra-slice token counts ($M = 1{,}024$ at $512^2$; $M = 16{,}384$ at $2048^2$; $p = 16$) fit memory-efficient global attention (e.g., FlashAttention).
4. **Lightweight Task Heads + Stride-1 CNN Boundary Refinement:** Lightweight linear/MLP probes leverage enriched SSL tokens for **classification and retrieval scoring**; in-plane surface normals come from raw intensity gradients, not from the probes. A trailing **stride-1 2D CNN spatial refiner** eliminates ViT patch-seam artifacts on native-resolution region crops prior to final 3D metric integration.

| Pipeline Dimension | Training-Free Memory-Bank Baseline (PatchCore / AnomalyDINO-style) | Proposed SSL Two-Tower Identification |
| :--- | :--- | :--- |
| **Feature Representation** | Frozen SSL ViT patch embeddings (same backbone). | Frozen SSL ViT embeddings fused with geometry-tagged Tower 1 priors. |
| **Operational Objective** | Nominal-vs-anomaly scoring by nearest-neighbor distance to a memory bank of nominal patches; no target identity, no pose. | **Target-Conditioned Identification** ("correlate live slices against known topology in Tower 1"). |
| **Trainable Scope** | None (memory bank only). | **Frozen SSL ViT** + lightweight Gated Cross-Attention, Linear Task Heads, & Stride-1 CNN Refiner (trainable parameter count: [TBD]). |
| **Native Capabilities** | Pixel-level anomaly maps and image-level scores; no target class, no 3D grouping, no measurement. | **Target classification**, **target retrieval**, **semantic correspondence**, 3D candidate grouping, & raw-gradient measurement. |
| **Role in Validation** | Bar to beat. | Must exceed baseline recall and precision to justify trained components. |

---

## 3. Data-Agnostic Ingestion Pipeline (3D Native vs. Time-Series 2D)

The front-end ingestion layer decouples sensor acquisition physics from the backbone weights, normalizing inputs into calibrated 2D slice streams paired with multi-angle 2D boundary projections. Every slice and view is tagged with its physical geometry (slice position, slice thickness, view angle).

| Input Modality | Acquisition Characteristics | Preprocessing & Projection Strategy | Downstream Capability |
| :--- | :--- | :--- | :--- |
| **Path A: Native 3D Volumetric Grid** | Pre-reconstructed 3D stack ($D \times H \times W$) with calibrated spatial spacing (e.g., sub-millimeter isotropic or thin-slice steps) and recorded slice thickness / slice sensitivity profile. | Extracts **tri-planar orthogonal flats** (XY, XZ, YZ) and **$N$ rotated volumetric slab projections** alongside native 2D interior cross-sections. | **Direct 3D Identification:** Preserves internal intensity/density values and global 3D pose without $O(V^2)$ 3D voxel attention. |
| **Path B: Time-Series 2D Scan Sequence** | Sequential 1D/2D cross-sections acquired over displacement/time ($T \times H \times W$) with encoder or 6-DoF pose metadata. | Audits displacement monotonicity, resamples variable sweep velocities onto calibrated spatial indices, and forms aligned multi-slice stacks. | **3D Reconstruction & Tracking:** Lifts sequential 2D target identifications into coherent 3D volumes, meshes, and trajectories using encoder/pose registration. Out-of-plane position comes from metadata, not learned depth. |

*Note:* If Path B frames are perspective camera images rather than cross-sections, a monocular depth probe becomes valid and may be added.

---

## 4. End-to-End Processing Stages

### Stage 1: Dual-Tower SSL Encoding & Early Semantic Correlation
- **Tower 1 (Topological Reminder Tower) — Macro Views:** Encodes tri-planar orthogonal flats and $N$ multi-angle 2D projections of the known target geometry or outer envelope (rendered at macro-scale resolution $H_1 \times W_1$ from nominal reference models or scan-derived outer boundaries) using the shared SSL ViT (patch size $p$). Each token receives explicit geometry embeddings $(\theta, z, u, v)$. Background token pruning retains $R_{\text{macro}} \le (N + 3) R_0$ compact **Prior Conditioning Tokens** (where $R_0 = H_1 W_1 / p^2$); pruned tokens keep their geometry embeddings, so pruning does not lose spatial layout. Because each token carries its own geometry, Tower 1 encodes global 3D pose and outer topology using strictly 2D tokens—requiring no 3D voxel grid. Macro views carry pose and context only.
- **Tower 1 — Matched-Plane Section (Nominal-Prior Mode):** For each live slice $s$, Tower 1 adds one nominal section cut at the same plane, rendered at $H_2 \times W_2$ and averaged over the slice sensitivity profile, contributing $\le M$ tokens. This is the only prior at live-slice scale; it sets the smallest deviation the prior can express.
- **Tower 2 (Live Stream Tower):** Tokenizes native high-resolution 2D interior cross-sections ($H_2 \times W_2$, where $H_2, W_2 > H_1, W_1$) at the same patch size $p$, producing $M = H_2 W_2 / p^2$ tokens per slice at stride $p$ (sub-patch sharpness is restored in Stage 3). Each query receives geometry embedding $(z, u, v)$.
- **Similarity & Gated Cross-Attention:** Two distinct operations:
  - *Retrieval score (fixed, untrained):* $s_{ij} = \langle \hat{f}_i, \hat{g}_j \rangle$, the cosine similarity between L2-normalized raw SSL features of Tower 2 patch $i$ and Tower 1 token $j$. For unit vectors $\lVert \hat{f} - \hat{g} \rVert^2 = 2 - 2\langle \hat{f}, \hat{g} \rangle$, so maximum score equals minimum Euclidean distance in the SSL embedding space. This score feeds the retrieval heads and the memory-bank baseline.
  - *Fusion (learned):* $Q = X_2 W_Q$, $K_1 = X_1 W_K$, $V_1 = X_1 W_V$; $A = \mathrm{softmax}(\hat{Q} \hat{K}_1^\top / \tau)$, with $\hat{Q}$ and $\hat{K}_1$ L2-normalized per head and $\tau$ a learned temperature; $X_2 \leftarrow X_2 + \tanh(\alpha)\, A V_1 W_O$. Similarity here is computed in the learned projected space, not the raw SSL space. (A fixed $1/\sqrt{d}$ scale on unit vectors bounds logits to $\pm 1/\sqrt{d}$—$\pm 0.036$ at $d = 768$—which gives near-uniform attention; hence $\tau$.)
  - *K/V caching:* Tower 1 macro views are encoded **once** per part and their Key/Value tensors ($K_1, V_1$) are cached across a stack of $S$ interior slices, amortizing macro-view encoding cost by $1/S$. The matched-plane section changes per slice and is re-encoded per slice (one extra backbone pass per slice).

### Stage 2: Multi-View Spatial Grouping & Candidate 3D Localization
- **Lightweight Token Probes:** Linear/MLP heads predict per-patch target classification and similarity retrieval scores directly from correlated Tower 2 tokens.
- **3D Candidate Grouping (Path A & Path B):** Using deterministic slice spacing and projection angles (Path A) or pose/encoder registration (Path B), per-slice detections are grouped across views to reject single-slice false positives and localize coherent **3D candidate regions of interest (ROIs)**.

### Stage 3: Native-Resolution 2D Edge Refinement & 3D Metric Integration
- **2D ROI Re-Projection & Refinement:** Confirmed 3D candidate ROIs index back into their corresponding **native-resolution 2D slices**, where a **stride-1 2D CNN spatial refiner** and **reciprocal edge matching** (mutual nearest-neighbor pairing between refined contour points and raw Canny edge points within `match_radius_px`, keeping only pairs that select each other) repair ViT patch-grid seams and snap contours onto exact raw signal gradients.
- **Physical 3D Output:** Refined cross-sectional contours are integrated across calibrated slice intervals ($V = \sum_i A_i \, \Delta z$) to output 3D volumetric masks, surface meshes, orientation vectors, and structural delta measurements. In-plane contours reach sub-unit precision; through-plane accuracy is bounded by slice thickness and the slice sensitivity profile. In-plane and through-plane uncertainty are reported separately.

---

## 5. Complexity Scaling & Engineering Advantages

- **Decoupled Complexity Scaling:** Intra-slice global attention in Tower 2 scales as $O(M^2)$ per layer, independent of view count $N$, while cross-attention scales linearly with $N$ as $O(M \cdot R)$, where $R = R_{\text{macro}} + M$. Tower 1 macro views render at lower spatial dimensions ($H_1 < H_2 \implies R_0 \ll M$) using the identical frozen patch stem $p$ and are cached across all $S$ slices; the matched-plane section adds $\le M$ tokens and one backbone pass per slice. The fixed retrieval score adds $(L - l_1)/L$ of a plain Tower 2 pass per slice when `heads.retrieval_layer: final`, and no extra passes when `prefix` is selected. Worked example ($p = 16$, $H_2 = 512$, $H_1 = 256$, $N = 16$): $M = 1{,}024$, $R_0 = 256$, $R \le 19 \cdot 256 + 1{,}024 = 5{,}888$; cross-attention $\approx 6.0 \times 10^6$ scores per head per layer per slice. High angular pose fidelity ($N = 8\text{–}16$) therefore adds minimal memory or latency overhead.
- **Few-Shot Sample Efficiency:** Combining frozen SSL semantic correspondence with explicit target priors in Tower 1 restricts training to lightweight adapters, linear probes, and the shallow CNN refiner—reducing overfitting risk on specialized datasets. Trainable parameters: [TBD]; frozen backbone parameters: [TBD].
- **Dual-Mode Conditioning:** Tower 1 operates identically in **Nominal-Prior Mode** (external reference/design model for target identification and structural delta inspection) or **Self-Topology Mode** (outer-envelope projections extracted from the scan itself for reference-free global pose and part-to-whole context). *Limitation:* Self-Topology priors come from the scan under inspection, so outer-surface deviations are already inside the prior and cannot be detected. Self-Topology Mode is limited to pose, part-to-whole context, and interior targets; outer-surface delta inspection requires Nominal-Prior Mode.
- **Modality Portability:** Switching between native 3D stacks and sequential 2D sweeps modifies only the front-end ingestion/resampling loader; the frozen SSL backbone carries over unchanged. Adapter, head, and refiner weights are fit to one modality's statistics and must be revalidated (and fine-tuned if needed) after a modality swap.

---

## 6. Research Validation Controls & Design Decisions
1. **Spatiotemporal Calibration & Jitter Bounds:** Enforcing deterministic slice-to-volume indexing via spatial spacing and slice-thickness metadata (Path A) and monotonic displacement resampling under variable sweep speeds (Path B).
2. **Baselines & Dual-Mode Conditioning:** Benchmarking frozen SSL ViT + gated cross-attention adapters against (a) a training-free memory-bank nearest-neighbor baseline on the same frozen backbone (PatchCore / AnomalyDINO-style)—the bar to beat—and (b) a scratch-trained model, across both **Nominal-Prior Mode** and **Self-Topology Mode**.
3. **Pareto Optimization of View Count ($N$) vs. Latency:** Profiling target retrieval recall, 3D IoU, and boundary precision across $N \in \{0, 4, 8, 16, 32\}$ with Tower 1 K/V caching and background token pruning enabled to establish exact angular saturation bounds. View spacing: $\Delta \theta = 180^\circ / N$ for line-integral (parallel-beam) projections; $\Delta \theta = 360^\circ / N$ for opaque outer-shell renders. $N = 0$ retains the three tri-planar flats.
4. **Prior-Reliance Controls:** (a) **No Tower 1** (all prior tokens removed) tests whether the prior adds value. (b) **Wrong-Part Tower 1** (prior from a different part) tests whether the prior drives the output. If (b) scores close to the full model, the prior is ignored. If (b) produces deviations that match the wrong part, the prior overrides the data (defect-erasure risk).
5. **Accuracy Reporting:** In-plane and through-plane boundary error reported separately, with through-plane error bounded against slice thickness.

---

## 7. Implementation Specification (Python)

This section is written for the coding agent. Requirement IDs (`R-xx-n`) are mandatory unless marked **SHOULD**. Each module lists its inputs, outputs, and acceptance test. Build in the milestone order of §7.10, and stop at each gate.

### 7.1 Scope and Design Decisions

| ID | Decision | Reason |
| :--- | :--- | :--- |
| D-1 | **PyTorch is the reference implementation.** All training and the canonical inference path use PyTorch ≥ 2.5. | DINOv2/DINOv3 weights are published for PyTorch. TorchTPU, CUDA, MPS, and CPU are all PyTorch devices. One autograd codebase. |
| D-2 | **Apple MLX is an inference backend in v1.** Weights are exported from PyTorch (`safetensors`) into an MLX mirror of the model. Training on Apple hardware uses PyTorch `mps`. | A second autograd implementation doubles the test surface. MLX training of the trainable modules is a v2 option once parity is proven. |
| D-3 | **Static shapes on every accelerator path.** No data-dependent tensor shapes inside the compiled forward pass. | XLA (the TPU compiler) recompiles for every new shape. Variable token counts from pruning would trigger a recompile per part. |
| D-4 | **CPU owns geometry; the accelerator owns tensors.** Ingestion, prior rendering, registration, 3D grouping, contour extraction, and metrology run on CPU (NumPy/SciPy). The backbone, adapters, heads, and refiner run on the accelerator. | Geometry code is branch-heavy and shape-variable. It is cheap on CPU and hard to compile. |
| D-5 | **The backbone is always frozen** (`requires_grad=False`, `eval()` mode, no dropout). | §2.1. Also allows feature caching (§7.6). |
| D-6 | **The CPU path is the numerical reference.** Every accelerator backend must pass a parity test against CPU fp32 (§7.9). | TorchTPU support for v6e/v5e/v5p is reported as experimental in the October 2026 release. |

### 7.2 Compute Backends

**Priority order:** TPU → CUDA → Apple GPU → CPU. Override with config key `runtime.backend` or env var `TWOTOWER_BACKEND`.

| Priority | Backend | Device | Role | Precision | Compile mode |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | TPU via TorchTPU (`google-pytorch/torch_tpu`) | `torch.device("tpu")` | Train + infer | bf16 compute, fp32 master weights | Debug in eager mode. Production: `torch.compile(model, backend="tpu")`. Set a persistent compile-cache directory. |
| 2 | NVIDIA CUDA | `torch.device("cuda")` | Train + infer | bf16 if `torch.cuda.is_bf16_supported()`, else fp16 with `GradScaler` | `torch.compile` (inductor) **SHOULD** be used for inference. |
| 3a | Apple MLX | `mlx.core` default GPU | Inference only (D-2) | fp16 or bf16; softmax in fp32 | `mx.compile` **SHOULD** be used. |
| 3b | Apple MPS | `torch.device("mps")` | Training on Apple | fp32 by default; fp16 autocast optional | Eager. Set `PYTORCH_ENABLE_MPS_FALLBACK=1` for unsupported ops. |
| 4 | CPU | `torch.device("cpu")` | Reference, CI, Stage 2–3 geometry | fp32 | Eager. |

**R-BE-1 — Device selection.** Implement `twotower/backend/device.py`:

```python
import importlib.util, os, platform, torch

def select_device(prefer: str | None = None, task: str = "train") -> str:
    """Return one of: 'tpu', 'cuda', 'mlx', 'mps', 'cpu'."""
    prefer = prefer or os.environ.get("TWOTOWER_BACKEND")
    if prefer:
        return prefer
    try:                                    # TorchTPU autoloads when its wheel is installed
        torch.empty(1, device="tpu")
        return "tpu"
    except (RuntimeError, AssertionError):
        pass
    if torch.cuda.is_available():
        return "cuda"
    is_apple = platform.system() == "Darwin" and platform.machine() == "arm64"
    if is_apple and task == "infer" and importlib.util.find_spec("mlx"):
        return "mlx"
    if is_apple and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
```

- **R-BE-2.** Log the selected backend, dtype, library versions, and device name at start-up. Write them into every output record (`provenance`, §7.7).
- **R-BE-3.** Keep all device-specific code in `twotower/backend/`. Model code takes a `torch.device` and a `dtype`. It contains no `if backend == ...` branches.
- **R-BE-4.** Use `torch.nn.functional.scaled_dot_product_attention` (SDPA) for every attention call. Pass `scale=` explicitly. `scale` must be a Python float: apply a learned temperature by dividing q by τ before the call (§7.5.4). Do not hand-write softmax attention.
- **R-BE-5.** Never call `.item()`, `.cpu()`, `.numpy()`, or Python `if` on tensor values inside a compiled forward pass. These force a host sync (TPU and CUDA) or a graph break.
- **R-BE-6.** Compute softmax, L2 normalization, and cosine similarity in fp32, even under bf16/fp16 autocast.

### 7.3 Repository Layout

```
twotower/
├── pyproject.toml              # extras: [tpu], [cuda], [mlx], [dev]
├── configs/default.yaml        # §7.8
├── src/twotower/
│   ├── backend/   device.py · precision.py · compile.py
│   ├── data/      schema.py · path_a.py · path_b.py · intensity.py
│   │              render_prior.py · registration.py · synthetic.py
│   ├── model/     backbone.py · geometry.py · tower1.py · adapter.py
│   │              tower2.py · heads.py · refiner.py · twotower.py
│   ├── retrieval/ similarity.py · memory_bank.py
│   ├── pipeline/  stage1.py · stage2_grouping.py · stage3_metrology.py · run.py
│   ├── metrics/   detection.py · segmentation.py · metrology.py
│   └── mlx_port/  export.py · model_mlx.py · parity.py
├── scripts/       train.py · infer.py · baseline.py · ablate.py · benchmark.py
└── tests/         unit/ · integration/ · parity/ · fixtures/
```

Core dependencies: `torch`, `timm` (backbone loading), `safetensors`, `numpy`, `scipy`, `scikit-image`, `trimesh` (CAD meshes), `pyyaml`, `pydantic` (schemas). Optional: `torch_tpu`, `mlx`, `faiss-cpu` (large memory banks), `open3d` (ICP), `connected-components-3d`.

### 7.4 Data Contracts and Tensor Shapes

**Notation:** S = slices in a stack · H2×W2 = live slice size · H1×W1 = macro-view size · p = patch size (14 for DINOv2, 16 for DINOv3) · M = (H2/p)(W2/p) · D = embedding dim · h = attention heads · d_h = D/h · N = rotated views · V = N + 3 macro views · R_max = padded macro-token count · K = target classes · T_sp = special tokens (CLS + registers).

| Object | Type / shape | dtype | Location | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `SliceStack.values` | `[S, 1, H2, W2]` | float32 | CPU | Physical units (e.g., attenuation). Never pre-windowed. |
| `SliceStack.z`, `.thickness` | `[S]` | float64 | CPU | mm. `thickness` is the slice sensitivity profile FWHM. |
| `SliceStack.spacing` | `(dy, dx)` | float64 | CPU | mm per pixel. |
| `SliceStack.valid` | `[S, H2, W2]` | bool | CPU | False where padded. |
| Live input | `[S, 3, H2, W2]` | bf16/fp32 | Accel. | 3-window map + ImageNet normalization. H2, W2 padded to a multiple of p and to a size bucket (R-DT-3). |
| `ViewSet.images` | `[V, 3, H1, W1]` | bf16/fp32 | Accel. | 3 tri-planar flats + N rotated views. |
| `ViewSet.geom` | `[V, 4]` = (θ, z, view_type, scale) | float32 | Accel. | θ in rad. `z` = NaN for projections (masked in embedding). `view_type` ∈ {0 flat, 1 projection, 2 shell}. |
| `ViewSet.alpha` | `[V, H1, W1]` | float32 | CPU | Foreground coverage; drives pruning. |
| Matched sections | `[S, 3, H2, W2]` | bf16/fp32 | Accel. | Nominal-Prior Mode only. Same window map as live input. |
| Backbone patch tokens | `[*, M, D]` | bf16/fp32 | Accel. | Special tokens split off and kept separate. |
| Prior features, layer l | `X1_l: [R_max + M, D]` per slice | bf16/fp32 | Accel. | Macro part `[R_max, D]` shared by all slices; matched part `[M, D]` per slice. |
| Prior mask | `[R_max + M]` | bool | Accel. | True = valid token. |
| Adapter K/V cache | `K_l, V_l: [1, h, R_max, d_h]` (macro) | bf16 | Accel. | **Inference only** (§7.5.3). |
| Head outputs | logits `[S, M, K]`; retrieval `[S, M]` | fp32 | Accel. → CPU | |
| Dense maps | `probs: [S, K, H2, W2]`; `retrieval: [S, 1, H2, W2]` | fp32 | CPU | Bilinear upsampling of head outputs, cropped to `valid`. |
| ROIs | list of `ROI(bbox_mm, slice_range, class_id, score)` | — | CPU | |
| Contours | per ROI, per slice: `[P, 2]` | float64 | CPU | Sub-pixel, in mm. |
| `MeasurementRecord` | JSON (§7.7) | — | CPU | |

- **R-DT-1.** Define all containers as `pydantic` models or frozen dataclasses in `data/schema.py`. Validate shapes and units at construction.
- **R-DT-2.** Path A and Path B loaders both return a `SliceStack`. Nothing downstream may know which path produced it.
- **R-DT-3 — Size buckets.** Pad H2×W2 to the smallest bucket in `runtime.size_buckets` (default `[518, 1036, 2072]` for p = 14; `[512, 1024, 2048]` for p = 16). Process S in fixed micro-batches of `runtime.slice_batch`, and pad the last batch. This yields a small, fixed set of compiled shapes.
- **R-DT-4 — Intensity map.** Each output channel c uses a window (center c_c, width w_c) in physical units: `ch_c = clip((v − c_c + w_c/2) / w_c, 0, 1)`, followed by ImageNet mean/std normalization. Windows are config values. The same map is applied to live slices, matched sections, and rendered views.

### 7.5 Module Specifications

#### 7.5.1 `data/` — Ingestion and Prior Rendering (CPU)

- **R-IN-1 — Path A** (`path_a.py`). Load a volume plus metadata (spacing, slice thickness, orientation). Extract slices along the configured axis. Output `SliceStack`.
- **R-IN-2 — Path B** (`path_b.py`). Load frames with encoder or pose values. Check that displacement is monotonic, and reject or flag reversals beyond `ingest.max_backtrack_mm`. Resample onto a uniform grid of step `ingest.resample_mm` by linear interpolation along displacement. Output `SliceStack`. Out-of-plane position comes from metadata only.
- **R-IN-3 — Registration** (`registration.py`, Nominal-Prior Mode). Extract the scan surface with marching cubes at the ISO50 threshold (halfway between background and material modes of the histogram). Align the CAD mesh: first by principal axes (PCA), then by point-to-plane ICP. Output pose `T ∈ SE(3)` and residual RMS (mm). If RMS exceeds `prior.max_icp_rms_mm`, set status `repeat_capture` with reason `"registration residual too high"`.
- **R-IN-4 — Renderer** (`render_prior.py`). Voxelize the posed mesh at scan spacing with `trimesh`, and assign nominal attenuation `prior.mu_nominal`. Then produce:
  - 3 tri-planar flats through the volume centroid.
  - N rotated views. Projections are parallel line integrals with Δθ = 180°/N. Shell renders are orthographic depth/silhouette images with Δθ = 360°/N.
  - One matched-plane section per live slice z_s.
  - All sections are averaged over the slice sensitivity profile: Gaussian along z with FWHM = `thickness[s]`.
  - Outputs: `ViewSet` (H1×W1) and matched sections (H2×W2). No OpenGL dependency is allowed (pure NumPy/SciPy).
- **R-IN-5 — Self-Topology Mode.** Threshold the scan at ISO50, fill internal holes, and keep the largest connected component as the outer envelope. Render it with the same renderer. Set `record.mode = "self"` so that outer-surface Δ requests return status `collect_different_data` (§5 limitation).
- **R-IN-6 — Synthetic phantom** (`synthetic.py`). Build procedural parts from primitives (box, cylinder, through-holes). Inject defects with known ground truth: spherical pores (r = 0.5–3 mm, μ = 0), inclusions (μ > μ_nominal), and surface bumps/dents (±0.2–1 mm). Simulate slices with SSP blur plus Gaussian noise (σ from config). Return the `SliceStack`, the nominal mesh, and ground-truth masks. Used for tests (§7.9) and as initial training data.

#### 7.5.2 `model/backbone.py` — Frozen SSL Backbone

- **R-BB-1.** Wrap DINOv2 or DINOv3 loaded through `timm` (config `model.backbone`, e.g. `vit_base_patch14_dinov2.lvd142m`, `vit_small_plus_patch16_dinov3.lvd1689m`). Verify model names and internal attribute names against the installed `timm` version. Do not hard-code private attributes outside this file.
- **R-BB-2.** Expose a uniform API:
  - `embed(img) -> x` — patch embedding plus positional encoding (absolute with interpolation for DINOv2; RoPE for DINOv3).
  - `n_blocks`
  - `block(l, x) -> x` — passes any RoPE arguments internally.
  - `final_norm(x)`
  - `n_special` — the T_sp count.
  - `split(x) -> (special, patch)` and `join(special, patch)`.
- **R-BB-3.** Freeze all parameters. Wrap backbone calls in `torch.no_grad()` when no adapter is downstream of them (the Tower 1 pass and the prefix before the first adapter).
- **R-BB-4 — License gate.** Record the backbone license in provenance. DINOv2 is Apache 2.0; DINOv3 uses the custom DINOv3 License. `scripts/infer.py --commercial` refuses DINOv3 unless `legal.dinov3_reviewed: true` is set in config.

#### 7.5.3 `model/geometry.py` and `model/tower1.py` — Prior Tokens

- **R-T1-1 — Geometry embedding.** Map Fourier features of (θ, z, u, v), plus a learned `view_type` embedding, through a 2-layer MLP to D. Use `G1` for prior tokens and `G2(z, u, v)` for live tokens. Replace NaN inputs with zero and set a learned "missing" flag. Geometry embeddings are added **inside the adapter** (pre-projection), never to the frozen backbone input.
- **R-T1-2 — Tower 1 pass.** Run the V macro views through the frozen backbone once per part. Capture patch tokens at every injection layer l ∈ `model.inject_layers`, and the final-norm patch tokens for the retrieval score (R-HD-2).
- **R-T1-3 — Pruning to a static size.** Compute each token's foreground coverage from `ViewSet.alpha` (average-pooled to the patch grid). Keep the top `R_max` tokens by coverage, using **one index set shared across all layers**. Pad with zeros to exactly `R_max` and set the mask False for padding. If more than R_max tokens are foreground, log a warning with the count.
- **R-T1-4 — Matched sections.** Encode the matched section for slice s through the frozen backbone, capturing the same layers. Do not prune it: keep exactly M tokens, and mask False where `valid` is False.
- **R-T1-5 — Caching rule.** Adapter projections (W_K, W_V) are trainable.
  - During **training**, cache only the backbone features `X1_l` (macro features once per part; matched features per slice). Recompute K/V every step.
  - During **inference**, cache the projected macro `K_l, V_l` once per part, amortized over S slices. Matched K/V are computed per slice.

#### 7.5.4 `model/adapter.py` — Gated Cross-Attention

Reference implementation. The maths must match §4 Stage 1 exactly.

```python
import math, torch, torch.nn as nn, torch.nn.functional as F

class GatedCrossAttention(nn.Module):
    def __init__(self, dim: int, heads: int, tau_init: float = 0.1,
                 tau_min: float = 0.01, tau_max: float = 1.0):
        super().__init__()
        self.h, self.dh = heads, dim // heads
        self.ln_q, self.ln_kv = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim)
        self.log_tau = nn.Parameter(torch.tensor(math.log(tau_init)))
        self.alpha = nn.Parameter(torch.zeros(()))        # tanh(0) = 0 → identity at init
        self.tau_min, self.tau_max = tau_min, tau_max

    def _heads(self, t):                                  # [B, T, D] -> [B, h, T, dh]
        b, n, _ = t.shape
        return t.view(b, n, self.h, self.dh).transpose(1, 2)

    def project_kv(self, x1, g1):                         # x1, g1: [B, R, D]
        kv_in = self.ln_kv(x1)
        k = F.normalize(self._heads(self.wk(kv_in + g1)).float(), dim=-1)
        v = self._heads(self.wv(kv_in))
        return k, v

    def forward(self, x2, g2, k, v, kv_mask):             # x2, g2: [B, M, D]; kv_mask: [B, R] bool
        # Safe-mask guard: a padded dummy slice has no valid key. Attend to all keys, then zero the result.
        row_has_valid = kv_mask.any(dim=-1, keepdim=True)                  # [B, 1]
        safe_mask = torch.where(row_has_valid, kv_mask, torch.ones_like(kv_mask))
        q = F.normalize(self._heads(self.wq(self.ln_q(x2) + g2)).float(), dim=-1)
        tau = self.log_tau.exp().clamp(self.tau_min, self.tau_max)
        q = q / tau                                       # learned temperature; SDPA `scale` must be a Python float
        out = F.scaled_dot_product_attention(
            q, k, v.float(), attn_mask=safe_mask[:, None, None, :], scale=1.0)
        out = out * row_has_valid[:, :, None, None].to(out.dtype)
        out = out.transpose(1, 2).reshape(x2.shape).to(x2.dtype)
        return x2 + torch.tanh(self.alpha) * self.wo(out)
```

- **R-AD-1.** K/V for slice s = concat(macro K/V `[1, h, R_max, d_h]` broadcast to the batch, matched K/V `[B, h, M, d_h]`). The mask is concatenated the same way.
- **R-AD-2.** Every real slice must have at least one valid key. Assert this in eager mode; in Self-Topology Mode, also assert R_valid ≥ 1 at Tower 1 build time. Padded dummy slices at the tail of a micro-batch (R-DT-3) have no valid key: the safe-mask guard in `forward` returns them unchanged, with no NaN and no host sync, on every backend. For the No-Tower-1 ablation (T-12), `ablate.py` runs with `adapters = {}` and retrains the heads; it does not pass an all-False mask.
- **R-AD-3.** Default injection layers: ViT-S/B (12 blocks) → `[4, 8]`; ViT-L (24 blocks) → `[6, 12, 18]`. Config key `model.inject_layers`.

#### 7.5.5 `model/tower2.py` — Live Stream Forward Pass

```python
def tower2_forward(bb, adapters, img, g2, prior):     # img: [B, 3, H2, W2]
    x = bb.embed(img)                                  # [B, T_sp + M, D]
    for l in range(bb.n_blocks):
        x = bb.block(l, x)                             # frozen
        if l in adapters:                              # adapters act on patch tokens only
            s, p = bb.split(x)
            k, v, mask = prior.kv(l)                   # R-T1-5, R-AD-1
            p = adapters[l](p, g2, k, v, mask)
            x = bb.join(s, p)
    return bb.split(bb.final_norm(x))[1]               # [B, M, D]
```

- **R-T2-1 — Identity test.** With every `alpha = 0`, `tower2_forward` must equal the plain frozen backbone output to within 1e-5 (fp32, CPU). This proves the adapters start as a no-op.

#### 7.5.6 `model/heads.py` and `retrieval/` — Heads and Baseline

- **R-HD-1 — Classification head.** LayerNorm → Linear(D, K) on Tower 2 tokens. Output `[S, M, K]` logits.
- **R-HD-2 — Retrieval score.** Fixed, untrained: `s_i = max_j ⟨f̂_i, ĝ_j⟩` over valid prior tokens, using **raw backbone features** (not adapter projections), in fp32. Config `heads.retrieval_layer`:
  - `final` (default): live features need a plain (adapter-free) pass of blocks `inject_layers[0] … L−1`. That pass reuses the shared prefix and costs about (L − l₁)/L of one backbone pass per slice.
  - `prefix`: uses the features at layer `inject_layers[0]`, which are already computed. Free, but the features are less semantic.
- **R-HD-3 — Memory-bank baseline** (`memory_bank.py`).
  - Store final-layer patch features from good-part slices in a memory bank.
  - Optionally reduce the bank by greedy k-center coreset sampling to `baseline.bank_size`.
  - Score each test patch by `1 − max cosine` to the bank. Use chunked matmul on the accelerator, or `faiss-cpu` if the bank exceeds memory.
  - It shares the backbone, intensity map, and buckets with the two-tower model. No training.

#### 7.5.7 `pipeline/stage2_grouping.py` — 3D Candidate Grouping (CPU)

- **R-S2-1.** Upsample class probabilities to `probs: [S, K, H2, W2]` and retrieval scores to `retrieval: [S, 1, H2, W2]` (bilinear), and crop to `valid`.
- **R-S2-2.** Threshold `probs` at `stage2.threshold` per class k ∈ 0..K−1. Optional unseen-anomaly channel (`class_id = K`): where `(1 − retrieval) > stage2.retrieval_anomaly_threshold`. This channel is valid in Nominal-Prior Mode only, because a Self-Topology prior holds no nominal interior to compare against. Label 3D connected components (26-connectivity) using physical spacing (dy, dx, Δz).
- **R-S2-3.** Reject components spanning fewer than `stage2.min_slices` slices, unless the component's in-plane extent is below one slice thickness (then flag `collect_different_data`, reason `"target thinner than slice; thinner slices needed"`).
- **R-S2-4.** Output ROIs with a physical bounding box (mm), padded by `stage2.margin_mm`.

#### 7.5.8 `model/refiner.py` and `pipeline/stage3_metrology.py` — Refinement and Metrology

- **R-S3-1 — Refiner input.** A native-resolution crop per ROI per slice with 4 channels: normalized raw intensity, Sobel gradient magnitude, upsampled class probability, and upsampled retrieval score. Pad the crop to a fixed bucket size (static shapes).
- **R-S3-2 — Refiner architecture.** 6 × [3×3 conv, stride 1, 32 channels, GroupNorm(8), GELU] with dilations (1, 1, 2, 4, 1, 1), then a 1×1 conv to one logit. The receptive field is 21 px, which exceeds one patch (p ≤ 16), so the refiner can see across patch seams.
- **R-S3-3 — Sub-pixel contour.** `skimage.measure.find_contours(prob, 0.5)`, converted to mm.
- **R-S3-4 — Reciprocal edge matching.** Extract raw edge points with Canny on the raw crop (σ from config) at sub-pixel resolution. Build KD-trees for contour points and edge points. A pair (c, e) is kept only if e is c's nearest edge point **and** c is e's nearest contour point **and** ‖c − e‖ ≤ `stage3.match_radius_px`. Snap matched contour points to e; keep unmatched points as refined. Record `match_fraction`.
- **R-S3-5 — Metrology.**
  - Area per slice: shoelace formula (mm²).
  - Volume: V = Σ Aᵢ·Δz (Cavalieri estimator).
  - Orientation: principal axes from PCA of mask voxel centers in mm.
  - Surface area: marching cubes on the stacked refined mask.
  - Signed Δ to nominal (Nominal-Prior Mode only): distance from refined contour points to the registered nominal surface.
- **R-S3-6 — Uncertainty.**
  - In-plane: σ_xy = RMS residual of matched pairs (mm).
  - Through-plane: σ_z = Δz/2 at each end cap.
  - Volume: report two values, where Pᵢ is the contour perimeter. `σ_V_stat = sqrt(Σᵢ (Pᵢ·σ_xy·Δz)² + (A_first² + A_last²)·(Δz/2)²)` treats slice errors as independent; T-10 uses it. `σ_V_sys = Σᵢ Pᵢ·σ_xy·Δz + (A_first + A_last)·Δz/2` is the conservative bound for errors that are coherent across slices (e.g., a constant edge-threshold bias).
  - Report σ_xy and σ_z separately (§6.5).

### 7.6 Training Specification

- **R-TR-1 — Trainable modules:** geometry MLPs, adapters, classification head, refiner. Everything else is frozen. Log the trainable and frozen parameter counts (fills the [TBD] fields in §2 and §5).
- **R-TR-2 — Prefix cache.** Backbone activations `[T_sp + M, D]` before the first injection layer (special tokens included) do not depend on trainable parameters. Cache them to disk per slice (fp16 `safetensors`, about 1.5 MB per slice at M = 1,024, D = 768; about 25 MB per slice at the 2048² bucket). The cache is bounded by `train.max_prefix_cache_gb`; beyond that limit, compute the prefix on the fly. Training steps start at block `inject_layers[0]`.
- **R-TR-3 — Losses.**
  - Patch classification: focal BCE with **soft targets** equal to each patch's ground-truth coverage fraction, so a 1 mm pore inside an 8 mm patch is not labeled 0.
  - Refiner: BCE + Dice on native-resolution ROI masks.
  - Total loss: `L = λ_cls·L_cls + λ_ref·L_ref`, weights in config.
- **R-TR-4 — Optimizer.** AdamW, lr 1e-4 (adapters/heads) and 3e-4 (refiner), cosine schedule, warm-up 500 steps, weight decay 0.05. Do **not** apply weight decay to `alpha` or `log_tau`.
- **R-TR-5 — Data splits.** Split by **part**, never by slice. Slices of one part are strongly correlated, so a slice-level split leaks.
- **R-TR-6 — Seeds.** Run 3 seeds for every reported comparison. Report mean ± std.

### 7.7 Output Record and Status

Every measurement returns value, unit, uncertainty, and a status with a specific reason (same contract as `cv-measure`).

```json
{
  "target_id": "part042_roi003",
  "class": "pore",
  "score": 0.93,
  "mode": "nominal",
  "roi_bbox_mm": [[x0, y0, z0], [x1, y1, z1]],
  "volume_mm3": {"value": 4.18, "sigma_stat": 0.19, "sigma_sys": 0.41},
  "surface_area_mm2": {"value": 12.6, "sigma": 1.1},
  "principal_axes": [[...], [...], [...]],
  "delta_to_nominal_mm": {"value": -0.12, "sigma": 0.05},
  "sigma_xy_mm": 0.04,
  "sigma_z_mm": 0.25,
  "match_fraction": 0.87,
  "status": "accept",
  "reason": "",
  "provenance": {"backend": "tpu", "dtype": "bf16", "backbone": "...", "license": "...",
                 "weights_sha256": "...", "config_sha256": "...", "code_version": "..."}
}
```

| Status | Example triggers (thresholds in config) |
| :--- | :--- |
| `accept` | All checks pass. |
| `repeat_capture` | `match_fraction < stage3.min_match_fraction`; ICP residual above limit; noise σ above limit; target cut off by the edge of the scan. |
| `collect_different_data` | Target thinner than the slice thickness; outer-surface Δ requested in Self-Topology Mode; target outside the scanned field of view. |

### 7.8 Configuration (`configs/default.yaml`)

```yaml
runtime:
  backend: auto            # auto | tpu | cuda | mlx | mps | cpu
  dtype: auto              # auto -> per §7.2 table
  size_buckets: [512, 1024, 2048]
  slice_batch: 8
  compile_cache_dir: ~/.cache/twotower/xla
model:
  backbone: vit_base_patch16_dinov3.lvd1689m   # verify name in installed timm
  inject_layers: [4, 8]
  heads: 12
  tau_init: 0.1
  R_max: 4864              # (N + 3) * R0 for N=16, H1=256, p=16
  num_classes: 3           # e.g. pore, inclusion, surface deviation
heads:
  retrieval_layer: final   # final | prefix (R-HD-2)
prior:
  mode: nominal            # nominal | self
  n_views: 16
  view_kind: projection    # projection (180/N) | shell (360/N)
  H1: 256
  mu_nominal: 1.0
  max_icp_rms_mm: 0.1
intensity:
  windows: [[c0, w0], [c1, w1], [c2, w2]]     # physical units; set per material
ingest:
  resample_mm: 0.5
  max_backtrack_mm: 0.05
stage2: {threshold: 0.5, min_slices: 2, margin_mm: 2.0, retrieval_anomaly_threshold: null}   # null = channel off
stage3: {match_radius_px: 2.0, min_match_fraction: 0.6, canny_sigma: 1.0}
train:
  lr_adapter: 1.0e-4
  lr_refiner: 3.0e-4
  weight_decay: 0.05
  warmup_steps: 500
  lambda_cls: 1.0
  lambda_ref: 1.0
  seeds: [0, 1, 2]
  max_prefix_cache_gb: 50
baseline: {bank_size: 100000}
legal: {dinov3_reviewed: false}
```

### 7.9 Tests and Acceptance Criteria

| ID | Test | Pass condition |
| :--- | :--- | :--- |
| T-1 | Schema round-trip (Path A and Path B) | Same `SliceStack` fields; monotonic check rejects a reversed sequence. |
| T-2 | Cosine identity | ‖f̂ − ĝ‖² = 2 − 2⟨f̂, ĝ⟩ to 1e-6 on random unit vectors. |
| T-3 | Adapter identity (R-T2-1) | α = 0 → Tower 2 output equals backbone output to 1e-5 (CPU fp32). |
| T-4 | Static shapes | Two parts with different foreground token counts produce identical padded tensor shapes at every adapter. |
| T-5 | Pruning layout | Pruned tokens keep their (θ, z, u, v); one index set is used for all layers. |
| T-6 | Renderer slice profile | A matched section of the phantom correlates with its simulated live slice at Pearson r ≥ 0.95. |
| T-7 | Backend parity | Final tokens on each available accelerator vs CPU fp32: mean cosine ≥ 0.999 (bf16) on 3 fixtures. |
| T-8 | MLX parity | MLX vs PyTorch CPU fp32: max abs diff ≤ 1e-3 and mean cosine ≥ 0.9999 on 3 fixtures. |
| T-9 | Phantom detection | 3D pore recall ≥ 0.9 at ≤ 1 false positive per part for r ≥ 1 mm (synthetic). |
| T-10 | Uncertainty coverage | \|V_pred − V_true\| ≤ 2·σ_V_stat for ≥ 95% of phantom targets. Mean signed volume error is reported beside it, so a coherent bias is visible. |
| T-11 | Status logic | Each trigger in §7.7 produces the expected status and reason. |
| T-12 | Prior-reliance controls | `ablate.py` runs No-Tower-1 and Wrong-Part-Tower-1 and writes a comparison table. |

CI runs T-1 to T-6 and T-9 to T-11 on CPU for every commit. T-7 runs on each accelerator that is available. T-8 runs on Apple hardware.

### 7.10 Milestones and Stop Gates

| # | Milestone | Deliverable | Stop gate |
| :--- | :--- | :--- | :--- |
| M0 | Bootstrap | Repo, `select_device`, provenance logging, CPU CI | T-2 passes. A device smoke test passes on each available backend. |
| M1 | Data | Schemas, Path A/B loaders, intensity map, phantom, registration, renderer | T-1, T-5, T-6 pass. |
| M2 | Backbone + baseline | Backbone wrapper, prefix cache, memory-bank baseline | Baseline patch AUROC and recall at 1% FPR recorded on phantom validation set, 3 seeds. **This number is the bar.** |
| M3 | Two-tower | Geometry embedding, Tower 1, adapters, heads, training loop | T-3, T-4 pass. The two-tower model beats M2 on recall at 1% FPR with non-overlapping ±1 std across 3 seeds. **If not, stop and report; do not continue to M4.** |
| M4 | Stage 2 | 3D grouping and ROIs | T-9 passes. |
| M5 | Stage 3 | Refiner, contours, reciprocal edge matching, metrology, records | T-10, T-11 pass. |
| M6 | Ablations | N sweep {0, 4, 8, 16, 32}, prior-reliance controls, mode comparison, latency and peak memory per backend | T-12 table complete. |
| M7 | MLX port | `mlx_port/` export, MLX model mirror, parity script | T-8 passes. |

---

## 8. Architecture Diagrams

The diagrams below are Mermaid source. They render natively on GitHub and in most Markdown viewers. PNG copies accompany this handout. Colour key: blue = CPU module, orange = accelerator module, green = output.

### 8.1 System Data Flow (module map)

Each block names the package that implements it (§7.3). Edge labels give tensor shapes (§7.4).

```mermaid
flowchart TB
  subgraph ING["① INGESTION · CPU · twotower/data/"]
    direction LR
    A["Path A loader<br/>3D grid D×H×W<br/>spacing + slice thickness"]
    B["Path B loader<br/>T×H×W + encoder / pose<br/>monotonic check → resample"]
    SS["SliceStack<br/>S×1×H2×W2 (physical units)<br/>z[S] · thickness[S] · spacing"]
    WIN["3-window intensity map<br/>ImageNet norm · pad to multiple of p"]
    A --> SS
    B --> SS
    SS --> WIN
  end

  subgraph PRI["② PRIOR SOURCE · CPU · twotower/data/render_prior.py"]
    direction LR
    MODE{"Tower 1<br/>mode"}
    CAD["Nominal CAD mesh<br/>PCA + ICP registration → pose T"]
    SELF["Self-Topology<br/>outer envelope from scan"]
    REN["Renderer (SSP-averaged)<br/>3 tri-planar flats + N views @ H1×W1<br/>1 matched-plane section / slice @ H2×W2"]
    MODE -->|Nominal| CAD --> REN
    MODE -->|Self| SELF --> REN
  end

  subgraph ACC["③ ACCELERATOR · TPU › CUDA › MLX/MPS › CPU · twotower/model/"]
    direction LR
    BB1["Frozen SSL ViT<br/>(shared weights)<br/>Tower 1 pass"]
    PR["Prune + pad → R_max<br/>valid-token mask<br/>geometry emb (θ, z, u, v)"]
    KV[("Per-layer prior<br/>features X1_l<br/>K/V cache (inference)")]
    T2["TOWER 2<br/>Frozen SSL ViT blocks<br/>+ gated cross-attn adapters<br/>at layers L_inj"]
    HD["Heads<br/>patch class logits S×M×K<br/>retrieval score S×M"]
    BL["BASELINE<br/>memory-bank kNN<br/>(same backbone, no training)"]
    BB1 --> PR --> KV
    KV -->|"K/V per layer"| T2
    T2 -->|"S×M×D"| HD
  end

  subgraph ST2["④ STAGE 2 · CPU · twotower/pipeline/stage2_grouping.py"]
    direction LR
    UP["Upsample maps<br/>probs S×K×H2×W2<br/>retrieval S×1×H2×W2"]
    CC["3D connected components<br/>anisotropic spacing · min_slices"]
    ROI["3D ROIs (mm)"]
    UP --> CC --> ROI
  end

  subgraph ST3["⑤ STAGE 3 · accelerator + CPU · twotower/pipeline/stage3_metrology.py"]
    direction LR
    CROP["Native-res crop (4 ch)<br/>raw · gradient magnitude<br/>class prob · retrieval score"]
    REF["Stride-1 CNN refiner"]
    CON["Sub-pixel contour<br/>(iso 0.5)"]
    REM["Reciprocal edge matching<br/>mutual NN to raw edges"]
    MET["Metrology<br/>V = Σ Aᵢ·Δz · area · axes<br/>Δ to nominal · σ_xy / σ_z"]
    OUT["MeasurementRecord JSON<br/>value · unit · uncertainty<br/>status · reason"]
    CROP --> REF --> CON --> REM --> MET --> OUT
  end

  SS -. "scan (Self mode)" .-> SELF
  WIN -->|"S×3×H2×W2"| T2
  REN -->|"(N+3)×3×H1×W1 + matched S×3×H2×W2"| BB1
  WIN -.->|"good-part slices"| BL
  HD --> UP
  ROI --> CROP
  SS -->|"raw slices"| CROP
  REN -.->|"nominal surface"| MET

  classDef cpu fill:#eef3f8,stroke:#4a6a8a,color:#1d2b3a
  classDef acc fill:#fdf1e6,stroke:#b36b2c,color:#3a2410
  classDef out fill:#e9f6ec,stroke:#3c8a50,color:#173a20
  class A,B,SS,WIN,MODE,CAD,SELF,REN,UP,CC,ROI,CON,REM,MET cpu
  class BB1,PR,KV,T2,HD,BL,CROP,REF acc
  class OUT out
```

### 8.2 Tower 2 Layer Stack and Adapter Detail

Frozen backbone blocks run unchanged. Adapters sit after blocks at the layers in `model.inject_layers`. Each adapter attends from live patch tokens to the prior tokens of the same layer depth.

```mermaid
flowchart LR
  subgraph T2["TOWER 2 LAYER STACK (frozen blocks, trainable adapters)"]
    direction LR
    IN["Live slice<br/>S×3×H2×W2"] --> EMB["Patch embed<br/>+ pos / RoPE<br/>S×(T_sp+M)×D"]
    EMB --> BA["Blocks 0 … l₁−1<br/>(frozen)"]
    BA --> PC[("Prefix cache<br/>training only")]
    BA --> AD1["Adapter @ l₁"]
    BA -. "only if retrieval_layer = final" .-> PL["Blocks l₁ … L−1<br/>no adapters (frozen)"]
    PL --> RS["Raw final features<br/>→ retrieval score (R-HD-2)"]
    AD1 --> BB["Blocks l₁ … l₂−1<br/>(frozen)"]
    BB --> AD2["Adapter @ l₂"]
    AD2 --> BC["Blocks l₂ … L−1<br/>(frozen)"]
    BC --> NRM["Final norm<br/>drop special tokens<br/>S×M×D"]
  end

  subgraph ADP["GATED CROSS-ATTENTION ADAPTER (layer l)"]
    direction TB
    X2["x₂ patch tokens<br/>S×M×D"] --> LQ["LN(x₂) + G₂(z,u,v)"]
    LQ --> WQ["W_Q → split heads<br/>L2-normalize"]
    X1["X1_l prior tokens<br/>[macro R_max | matched M]"] --> LK["LN(X1_l) + G₁(θ,z,u,v)"]
    LK --> WK["W_K → L2-normalize"]
    X1 --> WV["LN(X1_l) → W_V"]
    WQ --> SDPA["q ← q/τ (learned)<br/>SDPA, scale = 1<br/>valid-token mask"]
    WK --> SDPA
    WV --> SDPA
    SDPA --> WO["W_O"]
    WO --> G["× tanh(α), α₀ = 0"]
    G --> ADD(("+"))
    X2 --> ADD
    ADD --> Y["x₂′ → next frozen block"]
  end

  AD1 -. "detail" .-> ADP

  classDef frozen fill:#eef3f8,stroke:#4a6a8a,color:#1d2b3a
  classDef train fill:#fdf1e6,stroke:#b36b2c,color:#3a2410
  class EMB,BA,BB,BC,NRM,IN,PL,RS frozen
  class AD1,AD2,LQ,WQ,LK,WK,WV,SDPA,WO,G train
```
