import torch
from dataclasses import dataclass
from inferx.cache.base import BaseKVCache
from inferx.config import EngineConfig


@dataclass(frozen=True)
class MHALayerCache:
    k: torch.Tensor
    v: torch.Tensor


class MHAKVCache(BaseKVCache):
    def __init__(self, config: EngineConfig) -> None:
        super().__init__(config)

        self.device = self.config.device_config.device
        self.init_kv_pool()

    def init_kv_pool(self) -> None:
        model_config = self.config.model_config

        self.kv_pool = torch.empty(
            (
                2,  # K, V
                self.num_pages,
                self.page_size,
                model_config.hf_config.num_hidden_layers,
                model_config.hf_config.num_key_value_heads,
                model_config.hf_config.head_dim,
            ),
            dtype=model_config.dtype,
            device=self.device,
        )

    def get_layer_cache(self, layer_id: int) -> MHALayerCache:
        return MHALayerCache(
            k=self.kv_pool[0, :, :, layer_id, :, :],
            v=self.kv_pool[1, :, :, layer_id, :, :],
        )
