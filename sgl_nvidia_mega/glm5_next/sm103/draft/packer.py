# SPDX-License-Identifier: Apache-2.0
"""Losslessly pack an exponent-bounded BF16 shard for the SM103 draft head."""

import torch

_TILES_PER_CHUNK = 32
_BIAS = 93 << 7


def _pack_tiles(w, out, tail, shifts):
    tiles = out.shape[0]
    # PTX m16n8k16 A fragment. Lane = 4*(row % 8) + (k % 8)//2,
    # register = 2*((k % 16)//8) + (row % 16)//8, half = k % 2.
    u = (
        w.view(torch.int16)
        .view(tiles, 2, 8, 256, 2, 4, 2)
        .permute(0, 3, 2, 5, 4, 1, 6)
        .contiguous()
        .view(tiles, 16, 16, 32, 4, 2)
        .to(torch.int32)
    )
    # Bias each half independently. Exactly exponent fields 93..124
    # yield zero in bits 12..14, regardless of sign or mantissa.
    u.sub_(_BIAS)
    invalid = (u & 0x7000).any()

    # For j in 0..2 put the 12 low bits of step 13+j in four 3-bit
    # slices in steps 4*j through 4*j+3. The signs share step 12.
    extra = u[:, :, 13:]
    chunks = (extra.unsqueeze(3) >> shifts) & 7
    out.copy_(u[:, :, :12] | (chunks.flatten(2, 3) << 12))
    signs = (
        ((extra[:, :, 0] >> 3) & 0x1000)
        | ((extra[:, :, 1] >> 2) & 0x2000)
        | ((extra[:, :, 2] >> 1) & 0x4000)
    )
    tail.copy_(u[:, :, 12] | signs)
    return invalid


@torch.no_grad()
def pack(w: torch.Tensor) -> torch.Tensor:
    """Return 12 group-major planes and one tile-major plane as flat int32.

    Input must be contiguous BF16 [N, 4096] with biased exponents 93..124.
    Run once before graph capture. All chunks share one host validation sync.
    """
    if w.dtype != torch.bfloat16 or not w.is_contiguous():
        raise ValueError("Expected a contiguous BF16 LM-head shard")
    if w.ndim != 2 or w.shape[1] != 4096 or w.shape[0] % 16:
        raise ValueError("Expected [N, 4096] with N divisible by 16")
    tiles = w.shape[0] // 16
    result = torch.empty(w.numel() // 32 * 13, device=w.device, dtype=torch.int32)
    # Same words as the ordinary 13-plane packer. Transpose the tile
    # and K-group dimensions of planes 0..11 for adjacent warp reads.
    planes = result.view(torch.int16).view(13, tiles, 16, 32, 4, 2)
    common = planes[:12].view(12, 16, tiles, 32, 4, 2).permute(2, 1, 0, 3, 4, 5)
    tail = planes[12]
    shifts = torch.arange(0, 12, 3, device=w.device, dtype=torch.int32).view(4, 1, 1, 1)
    invalid = torch.zeros((), dtype=torch.bool, device=w.device)
    for first in range(0, tiles, _TILES_PER_CHUNK):
        end = min(first + _TILES_PER_CHUNK, tiles)
        invalid.logical_or_(
            _pack_tiles(w[first * 16 : end * 16], common[first:end], tail[first:end], shifts)
        )
    if invalid.item():
        raise ValueError("13-bit packing requires all BF16 exponents in [93, 124]")
    return result
