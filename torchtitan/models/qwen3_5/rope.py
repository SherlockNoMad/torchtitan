# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch

from torchtitan.distributed.local_compile import local_compile
from torchtitan.models.common.rope import (
    _cos_sin_cache_rows,
    _maybe_check_max_pos,
    CosSinRoPE,
)


class MRoPE(CosSinRoPE):
    """Multi-dimensional RoPE for Qwen3.5 temporal/height/width positions.

    Standard per-layer RoPE: each full-attention layer owns an ``MRoPE`` and
    applies it through ``forward``, which rotates as ``CosSinRoPE`` does.
    Only the cache rows differ (``_reshape_cache``): for
    2D ``(num_tokens, 3)`` MRoPE positions it builds an interleaved cos/sin
    cache; for 1D ``(num_tokens,)`` text
    positions it falls back to the plain ``CosSinRoPE`` per-token lookup.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(CosSinRoPE.Config):
        mrope_section: list[int] = field(default_factory=lambda: [24, 20, 20])

    def __init__(self, config: Config):
        if len(config.mrope_section) != 3:
            raise ValueError(
                f"mrope_section must have 3 entries, got {config.mrope_section}."
            )
        if any(section < 0 for section in config.mrope_section):
            raise ValueError(
                f"mrope_section entries must be non-negative, got {config.mrope_section}."
            )
        if sum(config.mrope_section) != config.dim // 2:
            raise ValueError(
                f"mrope_section must sum to dim // 2 ({config.dim // 2}), "
                f"got {config.mrope_section}."
            )
        super().__init__(config)

    @property
    def _mrope_section(self) -> tuple[int, ...]:
        """``config.mrope_section`` as a tuple, the form kernel overrides match."""
        cfg = self.config
        assert isinstance(cfg, MRoPE.Config)
        return tuple(cfg.mrope_section)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        *,
        inverse: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # Subclasses with their own rotation (Flash Next's MRoPE) override forward too.
        return _mrope(
            query,
            key,
            positions,
            self.cache,
            inverse=inverse,
            mrope_section=self._mrope_section,
        )

    def _reshape_cache(
        self,
        query: torch.Tensor,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Build a query-broadcastable cos/sin cache (``_mrope_cache_rows``)."""
        cfg = self.config
        assert isinstance(cfg, MRoPE.Config)
        return _mrope_cache_rows(self.cache, query, positions, cfg.mrope_section)


def _mrope_cache_rows(
    cache: torch.Tensor,
    query: torch.Tensor,
    positions: torch.Tensor | None,
    mrope_section: Sequence[int],
) -> torch.Tensor:
    """``MRoPE._reshape_cache`` for a given cos/sin ``cache``.

    Dispatches on position rank: 2D ``(num_tokens, 3)`` MRoPE positions
    take the interleaved scatter; everything else (1D text positions or
    ``None``) falls back to the plain ``CosSinRoPE`` lookup.
    """
    if positions is not None and positions.ndim == 2:
        if positions.shape[-1] != 3:
            raise ValueError(
                "2D MRoPE positions must have shape (num_tokens, 3), "
                f"got {tuple(positions.shape)}."
            )
        return _compute_mrope_cache(cache, positions, mrope_section)
    return _cos_sin_cache_rows(cache, query, positions)


def _compute_mrope_cache(
    rope_cache: torch.Tensor,
    position_ids: torch.Tensor,
    mrope_section: Sequence[int],
) -> torch.Tensor:
    """Build the interleaved cos/sin cache for 3D MRoPE positions.

    Args:
        rope_cache: ``(max_context_length, dim * 2)`` cos/sin cache.
        position_ids: ``(num_tokens, 3)`` temporal/height/width positions.
        mrope_section: ``MRoPE.Config.mrope_section``.

    Returns:
        ``(num_tokens, 1, dim * 2)`` cache, broadcastable to the
        ``(num_tokens, n_heads, rotary_dim)`` query/key in
        ``apply_rotary_emb``.

    The scatter runs on plain local tensors carrying SPMD annotations.
    """
    pos = position_ids

    _maybe_check_max_pos(pos, max_valid_pos=rope_cache.shape[0] - 1)
    head_dim = rope_cache.shape[-1] // 2
    cos_cache = rope_cache[:, :head_dim]
    sin_cache = rope_cache[:, head_dim:]

    # Start from temporal positions for all dimensions, then overwrite the
    # height/width interleaved sections with their own position IDs.
    # ``pos`` is (num_tokens, 3); the last axis selects
    # temporal/height/width.
    t_pos = pos[..., 0].long()
    mrope_cos = cos_cache[t_pos]
    mrope_sin = sin_cache[t_pos]

    half = head_dim // 2
    for dim, offset in enumerate((1, 2), start=1):
        length = mrope_section[dim] * 3
        low = torch.arange(offset, length, 3, device=rope_cache.device)
        col_indices = torch.cat([low, low + half])
        dim_pos = pos[..., dim].long()
        mrope_cos[..., col_indices] = cos_cache[:, col_indices][dim_pos]
        mrope_sin[..., col_indices] = sin_cache[:, col_indices][dim_pos]

    return torch.cat([mrope_cos, mrope_sin], dim=-1).unsqueeze(1)


# The rope region with CosSinRoPE's options (see _cos_sin_rope in common/rope.py).
@local_compile(
    "rope",
    is_batch_invariant=True,
    is_bitwise=False,
    options={"combo_kernels": torch.version.hip is None},
)
def _mrope(
    query: torch.Tensor,
    key: torch.Tensor | None,
    positions: torch.Tensor | None,
    cache: torch.Tensor,
    *,
    inverse: bool = False,
    mrope_section: Sequence[int],
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """``MRoPE.forward``, with the module's ``cache`` buffer passed in."""
    rope_cache = _mrope_cache_rows(cache, query, positions, mrope_section)
    return CosSinRoPE.apply_rotary_emb(query, key, rope_cache, inverse=inverse)

