from __future__ import annotations

import torch

from twotower.backend.precision import autocast_context, module_param_dtype
from twotower.data.intensity import iter_slice_batches
from twotower.model.tower2 import extract_prefix
from twotower.model.twotower import PrefixCache, TwoTowerModel
from twotower.training.parts import PreparedPart, TrainBatch


class PrefixStore:
    """Serves frozen Tower 2 prefix activations for training batches from a `PrefixCache` (R-TR-2)."""

    def __init__(
        self,
        cache: PrefixCache,
        model: TwoTowerModel,
        slice_batch: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
        backend: str,
    ) -> None:
        self.cache = cache
        self.stats = {"hits": 0, "misses": 0, "stored": 0, "skipped_budget": 0}
        self._backbone = model.backbone
        self._first_inject = min(model.inject_layers)
        self._slice_batch = slice_batch
        self._device = device
        self._dtype = dtype
        self._backend = backend
        self._param_dtype = module_param_dtype(model.backbone)

    def keys(self, part: PreparedPart) -> list[str]:
        """Return one cache key per slice of `part`."""
        tag = self._backbone.model_name.replace(".", "_")
        stack = part.phantom.stack
        return [
            f"{stack.part_id}_s{s:04d}_{tag}_b{part.padded.bucket_size}_l{self._first_inject}"
            for s in range(stack.num_slices)
        ]

    def _compute(self, live: torch.Tensor, grid_hw: tuple[int, int]) -> torch.Tensor:
        with torch.no_grad(), autocast_context(self._backend, self._dtype):
            return extract_prefix(
                self._backbone,
                live.to(device=self._device, dtype=self._param_dtype),
                self._first_inject,
                grid_size=grid_hw,
            )

    def populate(self, part: PreparedPart, keys: list[str]) -> None:
        """Compute and store every slice of `part` that is not cached yet."""
        batches = iter_slice_batches(part.padded.live, part.padded.valid, self._slice_batch)
        for index, (live, _valid, n_real) in enumerate(batches):
            start = index * self._slice_batch
            batch_keys = keys[start : start + n_real]
            if all(key in self.cache for key in batch_keys):
                self.stats["hits"] += n_real
                continue
            self.stats["misses"] += n_real
            prefix = self._compute(live, part.padded.grid_hw)
            for i, key in enumerate(batch_keys):
                if key not in self.cache:
                    stored = self.cache.put(key, prefix[i])
                    self.stats["stored" if stored else "skipped_budget"] += 1

    def load(self, part: PreparedPart, keys: list[str], batch: TrainBatch) -> torch.Tensor:
        """Return `[slice_batch, T_sp + M, D]` prefix activations, recomputing on any miss."""
        slices: list[torch.Tensor] = []
        for key in keys[batch.start : batch.start + batch.n_real]:
            cached = self.cache.get(key, device=self._device, dtype=self._param_dtype)
            if cached is None:
                self.stats["misses"] += batch.n_real
                return self._compute(batch.live, part.padded.grid_hw)
            slices.append(cached)
        self.stats["hits"] += batch.n_real
        out = torch.zeros(
            (self._slice_batch, *slices[0].shape), dtype=self._param_dtype, device=self._device
        )
        out[: batch.n_real] = torch.stack(slices, dim=0)
        return out


__all__ = ["PrefixStore"]
