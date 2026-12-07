import torch
import torch.nn.functional as F
from dataclasses import dataclass
from inferx.backends.mha.base import BaseMHABackend
from inferx.runtime.batch import InferenceBatch
from inferx.cache.mha import MHALayerCache


@dataclass(frozen=True)
class TorchMHAMetadata:
    attn_masks: list[torch.Tensor | None]
    is_causal: list[bool]


class TorchMHABackend(BaseMHABackend[TorchMHAMetadata]):
    def build_forward_metadata(self, batch: InferenceBatch) -> TorchMHAMetadata:
        device = batch.positions.device
        metadata = TorchMHAMetadata(attn_masks=[], is_causal=[])

        for i, seq_len in enumerate(batch.seq_lens_cpu):
            query_len = batch.query_start_loc_cpu[i + 1] - batch.query_start_loc_cpu[i]

            if query_len == 0:
                mask, causal = None, False
            elif query_len == seq_len:
                mask, causal = None, True
            elif query_len == 1:
                mask, causal = None, False
            else:
                prefix_len = seq_len - query_len
                query_positions = prefix_len + torch.arange(query_len, device=device)
                key_positions = torch.arange(seq_len, device=device)
                mask = key_positions[None, :] <= query_positions[:, None]
                causal = False

            metadata.attn_masks.append(mask)
            metadata.is_causal.append(causal)

        return metadata

    def forward(
        self,
        q: torch.Tensor,  # [num_tokens, num_q_heads, head_dim]
        k: torch.Tensor,  # [num_tokens, num_kv_heads, head_dim]
        v: torch.Tensor,  # [num_tokens, num_kv_heads, head_dim]
        *,
        batch: InferenceBatch,
        kv_cache: MHALayerCache,  # k/v: [num_pages, page_size, num_kv_heads, head_dim]
        metadata: TorchMHAMetadata,
    ) -> torch.Tensor:
        num_q_heads = q.shape[1]
        num_kv_heads = k.shape[1]

        if num_q_heads % num_kv_heads != 0:
            raise ValueError(
                "The number of query heads must be divisible by num kv heads"
            )

        kv_cache.k[batch.out_page_ids, batch.out_page_offsets] = k
        kv_cache.v[batch.out_page_ids, batch.out_page_offsets] = v

        output = torch.empty_like(q)

        for i, seq_len in enumerate(batch.seq_lens_cpu):
            q_start = batch.query_start_loc_cpu[i]
            q_end = batch.query_start_loc_cpu[i + 1]

            if q_start == q_end:
                continue

            page_start = batch.cache_page_start_loc_cpu[i]
            page_end = batch.cache_page_start_loc_cpu[i + 1]
            page_ids = batch.cache_page_ids[page_start:page_end]

            # [seq_len, num_kv_heads, head_dim]
            keys = kv_cache.k[page_ids].flatten(0, 1)[:seq_len]
            # [seq_len, num_kv_heads, head_dim]
            values = kv_cache.v[page_ids].flatten(0, 1)[:seq_len]
            query = q[q_start:q_end]  # [query_len, num_q_heads, head_dim]

            # result: [1, num_q_heads, query_len, head_dim]
            result = F.scaled_dot_product_attention(
                # [1, num_q_heads, query_len, head_dim]
                query.transpose(0, 1).unsqueeze(0),
                # [1, num_kv_heads, seq_len, head_dim]
                keys.transpose(0, 1).unsqueeze(0),
                # [1, num_kv_heads, seq_len, head_dim]
                values.transpose(0, 1).unsqueeze(0),
                attn_mask=metadata.attn_masks[i],  # None or [query_len, seq_len]
                is_causal=metadata.is_causal[i],
                dropout_p=0.0,
                enable_gqa=(num_q_heads != num_kv_heads),
            )

            # [query_len, num_q_heads, head_dim]
            output[q_start:q_end] = result.squeeze(0).transpose(0, 1)

        return output
