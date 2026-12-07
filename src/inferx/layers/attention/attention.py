import torch
from torch import nn
from typing import Generic
from inferx.backends.mha.base import BaseMHABackend, MetadataT
from inferx.runtime.batch import InferenceBatch
from inferx.cache.mha import MHALayerCache


class MultiHeadAttention(nn.Module, Generic[MetadataT]):
    def __init__(
        self, backend: BaseMHABackend[MetadataT], layer_cache: MHALayerCache
    ) -> None:
        super().__init__()

        self.backend = backend
        self.layer_cache = layer_cache

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        batch: InferenceBatch,
        metadata: MetadataT,
    ) -> torch.Tensor:
        return self.backend.forward(
            query, key, value, batch=batch, kv_cache=self.layer_cache, metadata=metadata
        )
