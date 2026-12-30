"""Minibatches gathered from registered data held on the training device.

scvi's ``AnnTorchDataset`` slices the AnnData/MuData on the host for every minibatch (a
CSR row slice and ``toarray`` for X, a DataFrame ``iloc`` for the protein matrix) and
Lightning then copies each key to the GPU. On a CUDA device with room for the whole
registered data, :class:`DataSplitter` copies every key to the device once and each
minibatch becomes an ``index_select`` with the sampler's own indices. Values, dtypes,
shapes and strides equal the host path's, so a fit gives the same numbers. Any other
case keeps the host path unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy.sparse import issparse
from scvi import settings
from scvi.dataloaders import DataSplitter as _ScviDataSplitter

# Rows densified per host-to-device copy while the device copy is built.
_BUILD_CHUNK_ROWS = 8192
# Share of the device's free memory the copy may take; the rest stays for the fit.
_MAX_FREE_FRACTION = 0.5


class _DeviceTorchDataset(torch.utils.data.Dataset):
    """Stand-in for ``AnnTorchDataset`` that gathers rows from device tensors."""

    def __init__(self, host_dataset, tensors: dict, transposed: dict, device: torch.device):
        super().__init__()
        self.host_dataset = host_dataset
        self.tensors = tensors
        self.transposed = transposed
        self.device = device

    def __len__(self):
        return len(self.host_dataset)

    def __getitem__(self, indexes):
        n_obs = len(self)
        if isinstance(indexes, slice):
            idx_arr = np.arange(*indexes.indices(n_obs), dtype=np.int64)
        elif isinstance(indexes, bool | np.bool_):
            raise TypeError(f"Boolean scalar index {indexes!r} is not supported.")
        elif isinstance(indexes, int | np.integer):
            i = int(indexes)
            idx_arr = np.array([i + n_obs if i < 0 else i], dtype=np.int64)
        elif isinstance(indexes, torch.Tensor):
            if indexes.dtype == torch.bool:
                if indexes.ndim != 1 or indexes.shape[0] != n_obs:
                    raise IndexError(f"Boolean index mask has shape {tuple(indexes.shape)}; expected ({n_obs},).")
                idx_arr = torch.nonzero(indexes, as_tuple=False).reshape(-1).cpu().numpy().astype(np.int64)
            else:
                idx_arr = indexes.detach().cpu().numpy().astype(np.int64, copy=False).reshape(-1)
                if idx_arr.size > 0 and idx_arr.min() < 0:
                    idx_arr = np.where(idx_arr < 0, idx_arr + n_obs, idx_arr)
        else:
            raw = np.asarray(indexes)
            if raw.dtype == np.bool_:
                if raw.ndim != 1 or raw.shape[0] != n_obs:
                    raise IndexError(f"Boolean index mask has shape {raw.shape}; expected ({n_obs},).")
                idx_arr = np.flatnonzero(raw).astype(np.int64)
            else:
                idx_arr = np.asarray(raw, dtype=np.int64).reshape(-1)
                if idx_arr.size > 0 and idx_arr.min() < 0:
                    idx_arr = np.where(idx_arr < 0, idx_arr + n_obs, idx_arr)
        # A pinned, non-blocking copy lets the host queue the gathers without waiting for
        # the device; a pageable copy makes torch wait for the stream after it.
        rows = torch.from_numpy(np.ascontiguousarray(idx_arr, dtype=np.int64))
        if self.device.type == "cuda":
            rows = rows.pin_memory().to(self.device, non_blocking=True)
        else:
            rows = rows.to(self.device)
        batch = {}
        for key, values in self.tensors.items():
            if self.transposed[key]:
                # Column-major like the host path's DataFrame slice: strides (1, n_rows).
                batch[key] = values.index_select(1, rows).t()
            else:
                batch[key] = values.index_select(0, rows)
        return batch


def _device_tensors(host_dataset, device: torch.device):
    """Copy every registered key of ``host_dataset`` to ``device``, or return None.

    None means the host path stays: a key of a type the copy does not cover, or not
    enough free device memory.
    """
    n_obs = len(host_dataset)
    if n_obs == 0:
        return None
    for key in host_dataset.keys_and_dtypes:
        data = host_dataset.data[key]
        if not (isinstance(data, np.ndarray | pd.DataFrame) or issparse(data)):
            return None
    # The host path's own two-row batch gives each key's dtype, row shape and layout.
    probe = host_dataset[[0, min(1, n_obs - 1)]]
    if list(probe) != list(host_dataset.keys_and_dtypes):
        return None
    transposed = {
        key: value.ndim == 2 and value.flags.f_contiguous and not value.flags.c_contiguous
        for key, value in probe.items()
    }
    need = sum(n_obs * value[0].nbytes for value in probe.values())
    free, _ = torch.cuda.mem_get_info(device)
    if need > _MAX_FREE_FRACTION * free:
        return None

    tensors = {}
    try:
        for key, value in probe.items():
            shape = (value.shape[1], n_obs) if transposed[key] else (n_obs, *value.shape[1:])
            tensors[key] = torch.empty(shape, dtype=torch.from_numpy(value[:0]).dtype, device=device)
        for start in range(0, n_obs, _BUILD_CHUNK_ROWS):
            end = min(start + _BUILD_CHUNK_ROWS, n_obs)
            chunk = host_dataset[np.arange(start, end)]
            for key, value in chunk.items():
                if transposed[key]:
                    tensors[key][:, start:end].copy_(torch.from_numpy(np.ascontiguousarray(value.T)))
                else:
                    tensors[key][start:end].copy_(torch.from_numpy(np.ascontiguousarray(value)))
    except torch.cuda.OutOfMemoryError:
        tensors.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return None
    return tensors, transposed


class DataSplitter(_ScviDataSplitter):
    """scvi's ``DataSplitter`` whose loaders gather minibatches on the CUDA device.

    The class keeps scvi's name because ``TrainRunner`` runs its early-stopping checks
    only for a splitter of that name. Training and validation loaders share one device
    copy, built on the first loader and dropped at teardown. The host path stays when
    ``device_cache=False``, when the splitter is not attached to a trainer on a CUDA
    device, when the loaders use worker processes, pinned memory, sparse tensors or a
    distributed sampler, when the AnnData/MuData is backed, or when the copy would take
    more than half the free device memory.
    """

    def __init__(self, *args, device_cache: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.device_cache = bool(device_cache)

    def _device_copy(self, host_dataset):
        if not self.device_cache:
            return None
        if not hasattr(self, "_device_cache"):
            trainer = getattr(self, "trainer", None)
            if trainer is None:
                return None
            self._device_cache = None
            device = trainer.strategy.root_device
            kwargs = self.data_loader_kwargs
            adata_obj = self.adata_manager.adata
            is_backed = bool(getattr(adata_obj, "isbacked", False))
            if not is_backed and hasattr(adata_obj, "mod"):
                is_backed = any(bool(getattr(m, "isbacked", False)) for m in adata_obj.mod.values())
            if (
                device is not None
                and device.type == "cuda"
                and not self.pin_memory
                and not self.load_sparse_tensor
                and not kwargs.get("distributed_sampler", False)
                and not kwargs.get("iter_ndarray", False)
                and kwargs.get("num_workers", settings.dl_num_workers) == 0
                and "sampler" not in kwargs
                and not is_backed
            ):
                built = _device_tensors(host_dataset, device)
                if built is not None:
                    self._device_cache = (*built, device)
        return self._device_cache

    def _on_device(self, loader):
        subset = loader.dataset if loader is not None else None
        if not isinstance(subset, torch.utils.data.Subset):
            return loader
        cache = self._device_copy(subset.dataset)
        if cache is not None:
            tensors, transposed, device = cache
            subset.dataset = _DeviceTorchDataset(subset.dataset, tensors, transposed, device)
        return loader

    def train_dataloader(self):
        """Create a train data loader."""
        return self._on_device(super().train_dataloader())

    def val_dataloader(self):
        """Create a validation data loader."""
        return self._on_device(super().val_dataloader())

    def teardown(self, stage: str | None = None):
        """Free the device copy once the fit ends."""
        cache = self.__dict__.pop("_device_cache", None)
        if cache is not None:
            cache[0].clear()
        super().teardown(stage)
