import torch
from abc import ABC, abstractmethod
from typing import Generic, TypeVar
from inferx.runtime.batch import InferenceBatch
from inferx.cache.mha import MHALayerCache

MetadataT = TypeVar("MetadataT")


class BaseMHABackend(ABC, Generic[MetadataT]):
    @abstractmethod
    def build_forward_metadata(self, batch: InferenceBatch) -> MetadataT: ...

    @abstractmethod
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        batch: InferenceBatch,
        kv_cache: MHALayerCache,
        metadata: MetadataT,
    ) -> torch.Tensor: ...
