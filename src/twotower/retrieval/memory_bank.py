from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from twotower.backend.precision import fp32_l2_normalize

logger = logging.getLogger("twotower.retrieval.memory_bank")


@contextlib.contextmanager
def _fp32_compute_context(device: torch.device) -> Iterator[None]:
    """Disable autocast so L2 normalization and cosine similarity execute in fp32 (R-BE-6)."""
    try:
        ctx: contextlib.AbstractContextManager[object] = torch.amp.autocast(
            device_type=device.type,
            enabled=False,
        )
    except RuntimeError:
        ctx = contextlib.nullcontext()
    with ctx:
        yield


def greedy_kcenter_coreset(
    features: torch.Tensor,
    target_size: int,
    seed: int = 0,
) -> torch.Tensor:
    """R-HD-3: Greedy k-center coreset sampling on L2-normalized fp32 features.

    On unit-norm vectors, ``||f_hat - g_hat||_2^2 = 2 - 2 <f_hat, g_hat>``, so selecting the
    sample with maximum Euclidean distance to the current coreset is equivalent to selecting
    the sample with minimum maximum-cosine similarity to already selected centers.

    Args:
        features:    [N, D] patch feature matrix.
        target_size: Maximum number of coreset centers to retain (>= 1).
        seed:        RNG seed used to select the initial center deterministically.

    Returns:
        [min(N, target_size), D] fp32 L2-normalized coreset feature tensor on ``features.device``.
    """
    if features.ndim != 2:
        raise ValueError(f"features must have shape [N, D], got {tuple(features.shape)}.")
    if target_size < 1:
        raise ValueError(f"target_size must be >= 1, got {target_size}.")

    num_points = int(features.shape[0])
    if num_points == 0:
        raise ValueError("features must be non-empty.")

    with torch.no_grad(), _fp32_compute_context(features.device):
        normed = fp32_l2_normalize(features, dim=-1)
        if num_points <= target_size:
            return normed.clone()

        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        first_idx = int(torch.randint(0, num_points, (1,), generator=generator).item())

        max_sim = torch.full(
            (num_points,),
            -float("inf"),
            dtype=torch.float32,
            device=normed.device,
        )
        selected_indices: list[int] = [first_idx]
        last_idx = first_idx

        for _ in range(target_size - 1):
            sim = torch.matmul(normed, normed[last_idx])
            max_sim = torch.maximum(max_sim, sim)
            max_sim[last_idx] = float("inf")
            last_idx = int(torch.argmin(max_sim).item())
            selected_indices.append(last_idx)

        idx_tensor = torch.tensor(selected_indices, dtype=torch.long, device=normed.device)
        return normed.index_select(0, idx_tensor).contiguous()


def _flatten_feature_inputs(features: torch.Tensor | Sequence[torch.Tensor]) -> torch.Tensor:
    """Normalize a tensor or sequence of tensors with trailing feature dim D into [N, D]."""
    if isinstance(features, torch.Tensor):
        if features.ndim < 2:
            raise ValueError(
                f"Expected features tensor with ndim >= 2 ([..., D]), got shape {tuple(features.shape)}."
            )
        return features.reshape(-1, features.shape[-1])

    tensors = list(features)
    if not tensors:
        raise ValueError("Cannot fit MemoryBankBaseline on an empty feature sequence.")

    flat_chunks: list[torch.Tensor] = []
    expected_dim: int | None = None
    target_device: torch.device | None = None

    for idx, tensor in enumerate(tensors):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Feature item at index {idx} must be a torch.Tensor, got {type(tensor)!r}.")
        if tensor.ndim < 2:
            raise ValueError(
                f"Feature item at index {idx} must have ndim >= 2, got shape {tuple(tensor.shape)}."
            )
        dim = int(tensor.shape[-1])
        if expected_dim is None:
            expected_dim = dim
            target_device = tensor.device
        elif dim != expected_dim:
            raise ValueError(
                f"Feature dimension mismatch at index {idx}: expected D={expected_dim}, got {dim}."
            )
        if tensor.numel() > 0:
            flat_chunks.append(tensor.detach().to(device=target_device).reshape(-1, dim))

    if not flat_chunks:
        raise ValueError("Cannot fit MemoryBankBaseline on zero patch features.")
    return torch.cat(flat_chunks, dim=0)


class MemoryBankBaseline:
    """R-HD-3: Training-free PatchCore / AnomalyDINO-style memory-bank baseline.

    Stores L2-normalized fp32 nominal patch features (optionally reduced via greedy k-center
    coreset sampling) and scores query patches by ``1.0 - max_cosine`` in fp32.
    """

    def __init__(
        self,
        bank_size: int = 100_000,
        chunk_size: int = 4096,
        use_faiss: bool = False,
        seed: int = 0,
    ) -> None:
        if bank_size < 1:
            raise ValueError(f"bank_size must be >= 1, got {bank_size}.")
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")

        self.bank_size: int = int(bank_size)
        self.chunk_size: int = int(chunk_size)
        self.use_faiss: bool = bool(use_faiss)
        self.seed: int = int(seed)
        self._bank: torch.Tensor | None = None
        self._faiss_index: Any | None = None

    @property
    def is_fitted(self) -> bool:
        return self._bank is not None

    @property
    def bank(self) -> torch.Tensor | None:
        return self._bank

    @property
    def num_entries(self) -> int:
        return 0 if self._bank is None else int(self._bank.shape[0])

    @property
    def feature_dim(self) -> int:
        if self._bank is None:
            raise RuntimeError("MemoryBankBaseline has not been fitted yet.")
        return int(self._bank.shape[1])

    def __len__(self) -> int:
        return self.num_entries

    def to(self, device: torch.device | str) -> MemoryBankBaseline:
        """Move the stored fp32 memory bank tensor to ``device``."""
        if self._bank is not None:
            self._bank = self._bank.to(device=device, dtype=torch.float32).contiguous()
        return self

    def _build_faiss_index(self, bank: torch.Tensor) -> Any | None:
        try:
            import faiss  # type: ignore[import-not-found]
        except ImportError:
            logger.warning(
                "use_faiss=True was requested, but 'faiss' is not installed; "
                "falling back to chunked matmul scoring."
            )
            return None

        bank_np = np.ascontiguousarray(bank.detach().cpu().numpy(), dtype=np.float32)
        index = faiss.IndexFlatIP(int(bank_np.shape[1]))
        index.add(bank_np)
        return index

    def fit(self, features: torch.Tensor | Sequence[torch.Tensor]) -> MemoryBankBaseline:
        """Build the fp32 unit-vector memory bank from nominal patch features."""
        flat = _flatten_feature_inputs(features)
        if flat.shape[0] == 0 or flat.shape[1] == 0:
            raise ValueError(
                f"Cannot fit MemoryBankBaseline on empty feature tensor of shape {tuple(flat.shape)}."
            )

        with torch.no_grad(), _fp32_compute_context(flat.device):
            if flat.shape[0] > self.bank_size:
                bank = greedy_kcenter_coreset(flat, target_size=self.bank_size, seed=self.seed)
            else:
                bank = fp32_l2_normalize(flat, dim=-1).contiguous()

        self._bank = bank.detach().contiguous()
        self._faiss_index = self._build_faiss_index(self._bank) if self.use_faiss else None
        return self

    def score(self, query_features: torch.Tensor) -> torch.Tensor:
        """Score ``[..., M, D]`` query patches by ``1.0 - max_cosine`` in fp32.

        Args:
            query_features: Tensor of shape ``[..., M, D]`` on any PyTorch device.

        Returns:
            fp32 anomaly scores of shape ``[..., M]`` in ``[0.0, 2.0]`` on ``query_features.device``.
        """
        if self._bank is None:
            raise RuntimeError("MemoryBankBaseline must be fitted before calling score().")
        if query_features.ndim < 2:
            raise ValueError(
                f"query_features must have shape [..., M, D], got {tuple(query_features.shape)}."
            )
        dim = int(self._bank.shape[1])
        if int(query_features.shape[-1]) != dim:
            raise ValueError(
                f"query_features last dimension ({query_features.shape[-1]}) does not match "
                f"memory bank feature dimension ({dim})."
            )

        out_shape = query_features.shape[:-1]
        if query_features.numel() == 0:
            return torch.empty(out_shape, dtype=torch.float32, device=query_features.device)

        with torch.no_grad(), _fp32_compute_context(query_features.device):
            q_flat = fp32_l2_normalize(query_features, dim=-1).reshape(-1, dim)
            num_queries = int(q_flat.shape[0])

            if self._faiss_index is not None:
                q_np = np.ascontiguousarray(q_flat.detach().cpu().numpy(), dtype=np.float32)
                sims, _ = self._faiss_index.search(q_np, 1)
                max_cos = torch.from_numpy(np.ascontiguousarray(sims[:, 0], dtype=np.float32)).to(
                    device=query_features.device,
                    dtype=torch.float32,
                )
            else:
                num_bank = int(self._bank.shape[0])
                max_cos = torch.full(
                    (num_queries,),
                    -float("inf"),
                    dtype=torch.float32,
                    device=query_features.device,
                )
                for b0 in range(0, num_bank, self.chunk_size):
                    b1 = min(b0 + self.chunk_size, num_bank)
                    bank_chunk_t = (
                        self._bank[b0:b1]
                        .to(device=query_features.device, dtype=torch.float32)
                        .transpose(0, 1)
                    )
                    for q0 in range(0, num_queries, self.chunk_size):
                        q1 = min(q0 + self.chunk_size, num_queries)
                        sim = torch.matmul(q_flat[q0:q1], bank_chunk_t)
                        chunk_max = sim.max(dim=-1).values
                        max_cos[q0:q1] = torch.maximum(max_cos[q0:q1], chunk_max)

            anomaly = (1.0 - max_cos.clamp(-1.0, 1.0)).clamp(0.0, 2.0)
            return anomaly.reshape(out_shape)

    def save(self, path: str | Path) -> None:
        """Persist the fitted memory bank and configuration to a ``safetensors`` file."""
        if self._bank is None:
            raise RuntimeError("Cannot save an unfitted MemoryBankBaseline.")

        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "bank_size": str(self.bank_size),
            "chunk_size": str(self.chunk_size),
            "use_faiss": "true" if self.use_faiss else "false",
            "seed": str(self.seed),
        }
        bank_cpu = self._bank.detach().to(device="cpu", dtype=torch.float32).contiguous()
        save_file({"bank": bank_cpu}, str(out_path), metadata=metadata)

    @classmethod
    def load(cls, path: str | Path) -> MemoryBankBaseline:
        """Load a fitted ``MemoryBankBaseline`` from a ``safetensors`` file."""
        in_path = Path(path)
        with safe_open(str(in_path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            bank = f.get_tensor("bank")

        if bank.ndim != 2 or bank.shape[0] == 0 or bank.shape[1] == 0:
            raise ValueError(f"Invalid saved memory bank tensor shape: {tuple(bank.shape)}.")

        bank_size = int(meta.get("bank_size", str(bank.shape[0])))
        chunk_size = int(meta.get("chunk_size", "4096"))
        use_faiss = meta.get("use_faiss", "false").lower() == "true"
        seed = int(meta.get("seed", "0"))

        instance = cls(
            bank_size=bank_size,
            chunk_size=chunk_size,
            use_faiss=use_faiss,
            seed=seed,
        )
        with torch.no_grad():
            instance._bank = fp32_l2_normalize(bank, dim=-1).contiguous()
        if instance.use_faiss:
            instance._faiss_index = instance._build_faiss_index(instance._bank)
        return instance


__all__ = [
    "MemoryBankBaseline",
    "greedy_kcenter_coreset",
]
