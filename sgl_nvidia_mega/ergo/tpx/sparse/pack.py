"""Pack one rank's N-split W2 slice for the sparse kernel, checking that every weight re-encodes exactly."""
import torch

ROWS = 512
# e2m1 magnitudes doubled: code&7 -> 2*value
_MAG2 = (0, 1, 2, 3, 4, 6, 8, 12)
# largest 4-bit scale code ex (decoded = v * 2^(ex-7)) keeping v * 2^(ex-7) <= 448
_EXMAX = (99, 15, 15, 15, 14, 14, 13, 13)


def _luts(dev):
    b = torch.arange(256, device=dev)
    m = torch.tensor(_MAG2, device=dev, dtype=torch.int32)
    lo, hi = m[b & 7], m[(b >> 4) & 7]
    return torch.maximum(lo, hi).to(torch.uint8)


def _exmax_lut(dev):
    t = torch.full((13,), 99, device=dev, dtype=torch.int32)
    for m, e in zip(_MAG2, _EXMAX):
        t[m] = e
    return t


def shifts(w, s, chunk=32):
    """w [E,N,K/2], s [E,N,K/32] uint8 -> (top [E] int32, ok [E] bool)."""
    ne = w.shape[0]
    lut, exl = _luts(w.device), _exmax_lut(w.device)
    top = torch.zeros(ne, dtype=torch.int32, device=w.device)
    ok = torch.ones(ne, dtype=torch.bool, device=w.device)
    for e0 in range(0, ne, chunk):
        ww, ss = w[e0:e0 + chunk], s[e0:e0 + chunk].int()
        n = ww.shape[0]
        mag = lut[ww.int()].view(*ss.shape, 16).amax(-1).int()
        live = mag > 0
        base = ss - 120
        lim = torch.where(live, exl[mag] - base, 1 << 20).flatten(1).amin(1)
        low = torch.where(live, base, 1 << 20).flatten(1).amin(1)
        bad = ((ss == 255) & live).flatten(1).any(1)
        empty = lim == 1 << 20
        t = torch.where(empty, 0, lim)
        # Keep the output scale 2^-top well inside the normal FP32 range.
        good = ~bad & (empty | ((low + t >= 1) & (t >= -40) & (t <= 40)))
        top[e0:e0 + n] = t
        ok[e0:e0 + n] = good
    return top, ok


def _decode_check(w, s, top):
    """Explicit check: every weight times 2^top survives an e4m3 round trip."""
    lut = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], device=w.device)
    b = torch.arange(256, device=w.device)
    pair = torch.stack([lut[b & 15], lut[b >> 4]], 1)
    sc = torch.exp2((s.int() - 127 + top.view(-1, 1, 1)).float())
    v = pair[w.int()].view(*s.shape, 32) * sc[..., None]
    return torch.equal(v.to(torch.float8_e4m3fn).float(), v)


def pack(w, s, chunk=16, verify=True):
    """-> (W, S, RS) or None if some weight cannot be re-encoded exactly."""
    ne, N, k2 = w.shape
    kc = 2 * k2
    nt = N // ROWS
    top, ok = shifts(w, s)
    if not bool(ok.all()):
        return None
    W = torch.empty(ne, nt, kc, ROWS // 2, dtype=torch.uint8, device=w.device)
    S = torch.empty(ne, nt, kc // 32, ROWS // 2, dtype=torch.uint8, device=w.device)
    for e0 in range(0, ne, chunk):
        ww, ss, tt = w[e0:e0 + chunk], s[e0:e0 + chunk], top[e0:e0 + chunk]
        n = ww.shape[0]
        if verify and not _decode_check(ww, ss, tt):
            return None
        p = ww.view(n, nt, ROWS // 2, 2, k2)
        a, c = p[:, :, :, 0], p[:, :, :, 1]
        o = W[e0:e0 + n].view(n, nt, k2, 2, ROWS // 2)
        o[:, :, :, 0] = ((a & 15) | ((c & 15) << 4)).transpose(2, 3)
        o[:, :, :, 1] = ((a >> 4) | (c & 0xF0)).transpose(2, 3)
        # All-zero blocks may lie outside the range; any valid code decodes them to zero.
        ex = (ss.int() - 120 + tt.view(-1, 1, 1)).clamp(1, 15).to(torch.uint8)
        x = ex.view(n, nt, ROWS // 8, 2, 4, kc // 32)
        S[e0:e0 + n] = (x[:, :, :, 0] | (x[:, :, :, 1] << 4)).view(n, nt, ROWS // 2, kc // 32).transpose(2, 3)
    return W, S, torch.exp2(-top.float())
