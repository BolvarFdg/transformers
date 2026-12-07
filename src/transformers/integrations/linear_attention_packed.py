# Copyright 2026 The HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Alternative functions used in linear attention models for when the sequences are packed together."""

from collections.abc import Callable
from functools import wraps
from typing import ParamSpec, TypeVar

import torch
from torch import nn

from ..activations import ACT2FN
from ..cache_utils import Cache
from ..generation.continuous_batching import PagedAttentionCache
from ..utils import is_flash_linear_attention_available


# Type hint magic to pass the type hint through the decorator
P = ParamSpec("P")
R = TypeVar("R")


def supports_varlen(varlen_func: Callable[..., R]) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator to re-route a function to a version of it that supports varlen inputs, if the `cu_seq_lens_q` keyword
    argument indicates packed sequences. The varlen version is called with the same arguments as the decorated
    function, so it should have the same signature.
    """

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            is_packed = kwargs.get("cu_seq_lens_q") is not None
            return varlen_func(*args, **kwargs) if is_packed else func(*args, **kwargs)

        return wrapper

    return decorator


def varlen_causal_conv1d_forward(
    conv1d: nn.Conv1d,
    hidden_states: torch.Tensor,
    cache: Cache | PagedAttentionCache | None,
    layer_idx: int,
    activation: str | None = None,
    state_idx: int = 0,
    **kwargs,
) -> torch.Tensor:
    """Version of `causal_conv1d_forward` for packed sequences, with the same signature. The sequences are packed as a
    batch of one, of shape [1, conv_dim, num_tokens]. For caching, this function accepts either no cache, or a
    PagedAttentionCache with cache indices. The regular Cache is not supported because it does not plan for packed
    sequences."""
    # No cache: create temporary states that will be discarded after the convolution
    if cache is None:
        batch_size = kwargs["cu_seq_lens_q"].shape[0] - 1
        state_len = conv1d.kernel_size[0] - 1
        conv_state = hidden_states.new_zeros(batch_size + 1, state_len, hidden_states.shape[1]).transpose(1, 2)
        cache_indices = torch.arange(1, batch_size + 1, device=hidden_states.device)
        has_previous_state = torch.zeros(batch_size, dtype=torch.bool, device=hidden_states.device)
    elif isinstance(cache, PagedAttentionCache):
        conv_state = cache.get_conv_state(layer_idx, state_idx=state_idx)
        _, cache_indices = cache.get_linear_state_indices(layer_idx, state_idx=state_idx, **kwargs)
        has_previous_state = cache.get_linear_state_history(layer_idx, state_idx=state_idx, **kwargs)

    # TODO: add a decode-specific path
    out = conv1d_and_update_varlen(
        hidden_states[0],
        conv1d.weight.squeeze(1),
        conv1d.bias,
        conv_state,
        kwargs["cu_seq_lens_q"],
        cache_indices,
        has_previous_state,
        activation,
    )
    return out[None]


# TODO: once vLLM's `causal_conv1d_fn` (same arguments) is on the Hub with a `layers` wrapper: decorate this with
# `use_kernel_forward_from_hub`, list it in the `use_kernelized_func` of the layers that use it, and add a mapping
def conv1d_and_update_varlen(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_state: torch.Tensor,
    cu_seq_lens_q: torch.Tensor,
    cache_indices: torch.Tensor,
    has_previous_state: torch.Tensor,
    activation: str | None = None,
) -> torch.Tensor:
    """Depthwise causal conv1d over packed sequences, with per-sequence conv states that are updated in place.

    Args:
        hidden_states: Packed inputs of shape [conv_dim, num_tokens]. Tokens past `cu_seq_lens_q[-1]` are padding.
        weight: Conv weight of shape [conv_dim, conv_kernel_size].
        bias: Optional conv bias of shape [conv_dim].
        conv_state: Cache of shape [cache_size, conv_dim, state_len], updated in place. Since the conv only sees
            conv_kernel_size at a time, state_len = conv_kernel_size - 1. Like vLLM, it is expected to be the transpose
            of a [cache_size, state_len, conv_dim] tensor (channels-last), which avoids copies.
        cu_seq_lens_q: Cumulative sequence lengths, shape [batch_size + 1].
        cache_indices: Physical index of each cached state, read then overwritten, shape [batch_size].
        has_previous_state: Bool tensor of shape [batch_size] indicating if the state in cache is initialized.
        activation: Name of the activation applied to the output or `None` for no activation.

    Returns:
        The output of shape [conv_dim, num_tokens], in the dtype of `hidden_states`.
    """
    conv_dim, num_tokens = hidden_states.shape
    conv_kernel_size = weight.shape[-1]
    state_len = conv_kernel_size - 1
    batch_size = cu_seq_lens_q.shape[0] - 1
    device = hidden_states.device
    cu_seq_lens_q = cu_seq_lens_q.long()
    cache_indices = cache_indices.long()

    # For each token, find its sequence index and its position in that sequence. Padding tokens are considered part of
    # the last sequence.
    token_idx = torch.arange(num_tokens, device=device)
    seq_idx = torch.searchsorted(cu_seq_lens_q[1:], token_idx, right=True).clamp_(max=batch_size - 1)
    positions = token_idx - cu_seq_lens_q[seq_idx]

    # Gather old states
    conv_state = conv_state.transpose(1, 2)  # [cache_size, state_len, conv_dim]
    old_states = conv_state[cache_indices]  # [batch_size, state_len, conv_dim]
    # Zero out un-initialized states
    old_states = old_states * has_previous_state[:, None, None].to(old_states.dtype)
    # Flatten the first two dims to get a token-major view
    num_state_tokens = batch_size * state_len
    old_states = old_states.reshape(num_state_tokens, conv_dim)
    # Attach the old_states to the hidden_states so we can gather tokens from one tensor
    all_states = torch.cat([old_states, hidden_states.transpose(0, 1).to(old_states.dtype)])

    # Perform the convolution in fp32 into a zero-init buffer
    out = torch.zeros((num_tokens, conv_dim), dtype=torch.float32, device=device)
    for i in range(conv_kernel_size):
        current_idx = conv_kernel_size - 1 - i
        relative_pos = positions - current_idx
        rows = torch.where(
            relative_pos >= 0,
            num_state_tokens + token_idx - current_idx,
            (seq_idx + 1) * state_len + relative_pos,
        )
        out += all_states[rows].float() * weight[:, i].float()

    # Apply bias and activation if needed
    out = out + bias.float() if bias is not None else out
    out = ACT2FN[activation](out) if activation is not None else out

    # New state = last state_len inputs of (old state ++ new tokens), gathered before writing back
    # TODO: can this be optimized / simplified?
    seqlens = cu_seq_lens_q[1:] - cu_seq_lens_q[:-1]  # [batch_size]
    rel_pos = seqlens[:, None] - state_len + torch.arange(state_len, device=device)[None]  # [batch_size, state_len]
    new_token_rows = num_state_tokens + cu_seq_lens_q[:-1, None] + rel_pos
    old_state_rows = torch.arange(1, batch_size + 1, device=device)[:, None] * state_len + rel_pos
    rows = torch.where(rel_pos >= 0, new_token_rows, old_state_rows)
    new_states = all_states[rows]  # [batch_size, state_len, conv_dim]
    conv_state.index_copy_(0, cache_indices, new_states.to(conv_state.dtype))

    return out.t().to(hidden_states.dtype)


def varlen_gated_delta_rule_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cache: Cache | PagedAttentionCache | None,
    layer_idx: int,
    state_idx: int = 0,
    **kwargs,
) -> torch.Tensor:
    """Version of `gated_delta_rule_forward` for packed sequences, with the same signature. The sequences are packed as
    a batch of one, of shape [1, num_tokens, num_heads, head_dim]. For caching, this function accepts either no cache,
    or a PagedAttentionCache with a read index. Only the `flash-linear-attention` kernel is supported for now."""
    if not is_flash_linear_attention_available():
        raise ImportError(
            "The gated delta rule needs `flash-linear-attention` for packed sequences: `pip install flash-linear-attention`"
        )
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    # Decode batches have a single token per sequence: their states are updated in place, without the chunk kernel,
    # which reads the sequence lengths on the host and thus cannot be captured in CUDA graphs
    if isinstance(cache, PagedAttentionCache) and kwargs.get("max_length_q") == 1:
        return paged_gated_delta_rule_decode(query, key, value, g, beta, cache, layer_idx, state_idx, **kwargs)

    initial_state = None
    if cache is not None:
        initial_state = cache.get_recurrent_state(layer_idx, state_idx=state_idx, **kwargs)

    core_attn_out, final_state = chunk_gated_delta_rule(
        query,
        key,
        value,
        g=g,
        beta=beta,
        initial_state=initial_state,
        output_final_state=cache is not None,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=kwargs["cu_seq_lens_q"],
    )
    if cache is not None:
        cache.update_recurrent_state(final_state, layer_idx, state_idx, **kwargs)
    return core_attn_out


def paged_gated_delta_rule_decode(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cache: PagedAttentionCache,
    layer_idx: int,
    state_idx: int = 0,
    **kwargs,
) -> torch.Tensor:
    """Version of `varlen_gated_delta_rule_forward` for decode batches, where each sequence has a single token. Each
    recurrent state is read and written in place in the paged cache, by the recurrent kernel of Gated DeltaNet 2. The
    gated delta rule is a special case of it, with the decay `g` and the gates `b` and `w` broadcast over the heads'
    key or value dimension, and `b = w = beta`."""
    from fla.ops.gdn2.fused_recurrent import fused_recurrent_gdn2_fwd

    # The packed batch of one becomes a batch of single-token sequences: [num_tokens, 1, num_heads, head_dim]
    query, key, value = (x.transpose(0, 1).contiguous() for x in (query, key, value))
    g, beta = (x.transpose(0, 1).unsqueeze(-1) for x in (g, beta))  # [num_tokens, 1, num_v_heads, 1]
    head_k_dim, head_v_dim = key.shape[-1], value.shape[-1]

    # Sequence i reads its state at state_idx[i, num_accepted_tokens - 1] and writes it at state_idx[i, t] after its
    # t-th token. With a single token per sequence, rows (write index, read index) and `num_accepted_tokens = 2`
    # make each sequence read its state at state_idx[i, 1] (its read index) and write at state_idx[i, 0] (write index)
    read_index, write_index = cache.get_linear_state_indices(layer_idx, **kwargs)
    state_indices = torch.stack([write_index, read_index], dim=1)

    kwargs["gathered"] = False  # for a paged cache, this lets the cache know to just return a view on recurrent states
    initial_state = cache.get_recurrent_state(layer_idx, state_idx=state_idx, **kwargs)

    core_attn_out, _ = fused_recurrent_gdn2_fwd(
        q=query,
        k=key,
        v=value,
        g=g.expand(-1, -1, -1, head_k_dim).contiguous(),
        b=beta.expand(-1, -1, -1, head_k_dim).contiguous(),
        w=beta.expand(-1, -1, -1, head_v_dim).contiguous(),
        initial_state=initial_state,
        inplace_final_state=True,
        ssm_state_indices=state_indices,
        num_accepted_tokens=torch.full_like(write_index, 2),
        use_qk_l2norm_in_kernel=True,
    )
    return core_attn_out.transpose(0, 1)
