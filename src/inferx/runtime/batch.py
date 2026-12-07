from dataclasses import dataclass
import torch


@dataclass
class InferenceBatch:
    # Request IDs in the same order as all per-request metadata.
    req_ids: list[str]
    # Number of requests in this execution step.
    batch_size: int
    # [num_tokens] Input token IDs, concatenated in request order.
    input_ids: torch.Tensor
    # [num_tokens] Absolute token positions within each request.
    positions: torch.Tensor
    # [batch_size] Context lengths including this step's input tokens.
    # These are target lengths, not confirmation that computation has completed.
    seq_lens: torch.Tensor
    seq_lens_cpu: list[int]
    # [batch_size] Number of input tokens processed per request in this step.
    extend_lens: torch.Tensor
    # [batch_size + 1] Prefix sums of extend_lens, starting at 0 and ending
    # at num_tokens; request i occupies input_ids[start[i]:start[i + 1]].
    query_start_loc: torch.Tensor
    query_start_loc_cpu: list[int]
    # KV cache metadata.
    # [total_pages] Physical page IDs concatenated in request order.
    # Each request contributes ceil(seq_lens[i] / page_size) page IDs.
    cache_page_ids: torch.Tensor

    cache_page_start_loc_cpu: list[int]
    # [num_tokens] Physical page receiving each input token's K/V.
    out_page_ids: torch.Tensor
    # [num_tokens] Token offsets within out_page_ids, in [0, page_size).
    # Offsets are measured in token slots, not bytes.
    out_page_offsets: torch.Tensor
