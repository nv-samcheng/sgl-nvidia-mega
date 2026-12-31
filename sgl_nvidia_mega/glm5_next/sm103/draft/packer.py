# SPDX-License-Identifier: Apache-2.0
"""Pack an immutable BF16 TP4 shard once. Keep all sign and mantissa bits."""

from sgl_nvidia_mega import agentx

import torch

_TILES_PER_CHUNK = 32
if agentx.MULTI_NODE_C1:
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
else:
    _TILE_GROUP = 2420
    _ROWS_PER_CHUNK = _TILES_PER_CHUNK * 16


    def _classify(w):
        """Put any row needing a 13th bit first and validate all exponents."""
        wide = torch.empty(w.shape[0], device=w.device, dtype=torch.bool)
        invalid = torch.zeros((), dtype=torch.bool, device=w.device)
        for start in range(0, w.shape[0], _ROWS_PER_CHUNK):
            end = min(start + _ROWS_PER_CHUNK, w.shape[0])
            bits = w[start:end].view(torch.int16) & 0x7FFF
            wide[start:end] = ((bits < (108 << 7)) | (bits >= (124 << 7))).any(dim=1)
            invalid.logical_or_(((bits < (93 << 7)) | (bits >= (125 << 7))).any())
        order = torch.argsort(wide.to(torch.int32), stable=True, descending=True)
        invalid, count = torch.stack([invalid.long(), wide.sum()]).tolist()
        if invalid:
            raise ValueError("Lossless packing requires BF16 exponents in [93, 124]")
        # Pad the wide group with up to 15 narrow rows. The converse would be lossy.
        return order, (count + 15) // 16


    def _tiles(rows):
        # PTX m16n8k16 A fragment for lane 4*(row%8)+(k%8)//2,
        # register 2*((k%16)//8)+(row%16)//8 and half k%2.
        tiles = rows.shape[0] // 16
        return (
            rows.view(torch.int16)
            .view(tiles, 2, 8, 256, 2, 4, 2)
            .permute(0, 3, 2, 5, 4, 1, 6)
            .contiguous()
            .view(tiles, 16, 16, 32, 4, 2)
            .to(torch.int32)
        )


if agentx.MULTI_NODE_C1:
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
else:
    @torch.no_grad()
    def pack(w: torch.Tensor):
        """Return the storage, original row indices, and count of wide tiles.

        Exponents in 108..123 need four bits. The remaining representable
        rows use five bits with a different bias. The CUDA decoder reconstructs
        original BF16 bit patterns prior to each FP32-accumulating HMMA.
        """
        if w.dtype != torch.bfloat16 or not w.is_contiguous():
            raise ValueError("Expected a contiguous BF16 LM-head shard")
        if w.ndim != 2 or w.shape[1] != 4096 or w.shape[0] % 16:
            raise ValueError("Expected [N, 4096] with N divisible by 16")
        tiles = w.shape[0] // 16
        if tiles % _TILE_GROUP:
            raise ValueError("Invalid tile group for the head width")
        order, nw = _classify(w)
        result = torch.empty((12 * tiles + nw) * 2048, device=w.device, dtype=torch.int32)
        if agentx.TP4_C1:
            # Write in the destination layout directly to avoid another full mirror.
            # All twelve early planes span every tile. Only wide tiles have a tail.
            common = (
                result[: 12 * tiles * 2048]
                .view(torch.int16)
                .view(6, tiles // _TILE_GROUP, 16, _TILE_GROUP, 32, 2, 4, 2)
                .permute(1, 3, 2, 0, 5, 4, 6, 7)
            )
        else:
            # Write in the destination layout directly to avoid another full mirror.
            # All twelve early planes span every tile. Only wide tiles have a tail.
            common = (
                result[: 12 * tiles * 2048]
                .view(torch.int16)
                .view(12, tiles // _TILE_GROUP, 16, _TILE_GROUP, 32, 4, 2)
                .permute(1, 3, 2, 0, 4, 5, 6)
            )
        tail = result[12 * tiles * 2048 :].view(torch.int16).view(nw, 16, 32, 4, 2)
        for start, end, wide in ((0, nw, True), (nw, tiles, False)):
            step = 3 if wide else 4
            shifts = torch.arange(0, 12, step, device=w.device, dtype=torch.int32).view(
                -1, 1, 1, 1
            )
            for i in range(start, end, _TILES_PER_CHUNK):
                stop = min(i + _TILES_PER_CHUNK, end)
                u = _tiles(w.index_select(0, order[16 * i : 16 * stop]))
                if wide:
                    u.sub_(93 << 7)
                    extra = u[:, :, 13:]
                    chunks = (extra.unsqueeze(3) >> shifts) & 7
                    encoded = u[:, :, :12] | (chunks.flatten(2, 3) << 12)
                    signs = (
                        ((extra[:, :, 0] >> 3) & 0x1000)
                        | ((extra[:, :, 1] >> 2) & 0x2000)
                        | ((extra[:, :, 2] >> 1) & 0x4000)
                    )
                    tail[i:stop].copy_(u[:, :, 12] | signs)
                else:
                    u.sub_(108 << 7)
                    extra = u[:, :, 12:]
                    bits = (extra & 0x7FF) | ((extra >> 4) & 0x800)
                    chunks = (bits.unsqueeze(3) >> shifts) & 15
                    encoded = u[:, :, :12] | (chunks.flatten(2, 3) << 11)
                if agentx.TP4_C1:
                    # Fold neighboring HMMA fragments into each lane's 32-byte read.
                    encoded = encoded.unflatten(2, (6, 2))
                # A chunk can cross a tile-group boundary.
                if _TILE_GROUP == 1:
                    common[i:stop, 0].copy_(encoded)
                else:
                    idx = torch.arange(i, stop, device=w.device)
                    common[idx // _TILE_GROUP, idx % _TILE_GROUP] = encoded.to(torch.int16)
        return result, order.int(), nw
