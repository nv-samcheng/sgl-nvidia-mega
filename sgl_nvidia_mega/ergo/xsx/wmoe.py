# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Adapted from FlashInfer's low_latency_blockscaled_gemm.py. This kernel
# schedules both projections in one grid and uses Ergo's ReLU² epilogue.
#
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""Persistent routed experts on the TRT-LLM shuffled MXFP4 weights, with
independent FC1 and FC2 shapes and a configurable token tile.

With xmode 1 the FC1 epilogue multicasts its MXFP8 output into every rank's
intermediate buffer and counts the fragment in on a per-tile counter; FC2
covers this rank's output channels over the full intermediate width. All FC1
work precedes FC2 in the queue, so a CTA waiting for its intermediate only
depends on work already claimed by running CTAs. With ssq 4 the FC2 epilogue
also multicasts each row's sum of squares over its 128 channels, summed in
DeepGEMM MegaMoE's order (8 fma per 8 channels, then a 16-lane butterfly).
"""

from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import torch
from cutlass import Float32, Int32, Int64, Uint8, Uint16, Uint32, cute
from cutlass.cute.nvgpu import LoadCacheMode, cpasync, tcgen05
from cutlass._mlir import ir
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from cutlass.experimental import primitives as prims
from cutlass.pipeline import (
    Agent,
    CooperativeGroup,
    PipelineAsync,
    PipelineUmmaAsync,
    PipelineUserType,
    make_pipeline_state,
    pipeline_init_arrive,
    pipeline_init_wait,
)
from cutlass.tensor_utils import LayoutEnum

from .primitives import (
    _asm,
    _f32_op,
    _ir,
    _ordered,
    mul_rn,
    pack_bf16x2_rn,
    round_bf16,
    fma_rn,
    add_rn,
)

EVICT_FIRST = Int64(0x12F0000000000000)
EXPERTS, HIDDEN, TOP_K = 256, 8192, 8
WORK_STAGES = 4
BAR_TMEM_ALLOC = 1
BAR_FC1_STORE = 2


@cute.jit
def gather(dst: cute.Pointer, src: cute.Pointer, nbytes: cutlass.Constexpr[int]):
    # Only the 16-byte activation copy can bypass L1.
    mode = LoadCacheMode.GLOBAL if nbytes == 16 else LoadCacheMode.ALWAYS
    op = cpasync.CopyG2SOp(mode)
    atom = cute.make_copy_atom(op, dst.dtype, num_bits_per_copy=nbytes * 8)
    layout = cute.make_layout((nbytes,))
    data = cute.make_tensor(cute.recast_ptr(src, dtype=dst.dtype), layout)
    cute.copy_atom_call(atom, data, cute.make_tensor(dst, layout))


@cute.jit
def pack_ue8m0_scales(a: Float32, b: Float32):
    # Flush before the zero check, but preserve subnormal scales for UE8M0.
    a = cute.arch.fmax(a, a, ftz=True)
    b = cute.arch.fmax(b, b, ftz=True)
    # A zero block gets scale 1.
    a = Float32(cutlass.select_(a == 0.0, Float32(448.0), a))
    b = Float32(cutlass.select_(b == 0.0, Float32(448.0), b))
    inv = Float32(1.0 / 448.0)
    x, y = cute.arch.mul_packed_f32x2((a, b), (inv, inv), rnd="rn", ftz=False)
    # Unsaturated round-up preserves the NaN code for infinity.
    return Uint32(
        Uint16(prims.cvt_f32x2_to_f8x2(y, x, cutlass.Float8E8M0FNU, rnd="rp"))
    )


@cute.jit
def quantize_e4m3x2(lo: Float32, hi: Float32, inverse_bits: Uint32):
    inv = inverse_bits.bitcast(Float32)
    lo, hi = cute.arch.mul_packed_f32x2((lo, hi), (inv, inv), rnd="rn", ftz=True)
    return Uint16(
        prims.cvt_f32x2_to_f8x2(hi, lo, cutlass.Float8E4M3FN, rnd="rn", sat="satfinite")
    )


@dsl_user_op
def max_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return _f32_op("max.f32 $0, $1, $2;", "=f,f,f", (a, b), loc, ip)


@dsl_user_op
def mega_ue8m0_scales(a: Float32, b: Float32, *, loc=None, ip=None) -> Uint32:
    """DeepGEMM get_e4m3_sf_and_sf_inv: ceil(log2(fmul_rn(amax, 1/448))), no
    floor and no zero case. Code of `a` in bits 0-7, of `b` in bits 8-15."""
    one = (
        "mul.rn.f32 s, {src}, 0f3B124925;\n\t"
        "mov.b32 u, s;\n\t"
        "shr.u32 {dst}, u, 23;\n\t"
        "and.b32 u, u, 0x7FFFFF;\n\t"
        "min.u32 u, u, 1;\n\t"
        "add.u32 {dst}, {dst}, u;\n\t"
    )
    return Uint32(
        _asm(
            T.i32(),
            _ir([Float32(a), Float32(b)], loc=loc, ip=ip),
            "{\n\t.reg .f32 s;\n\t.reg .u32 u, x, y;\n\t"
            + one.format(src="$1", dst="x")
            + one.format(src="$2", dst="y")
            + "and.b32 x, x, 255;\n\tand.b32 y, y, 255;\n\t"
            "shl.b32 y, y, 8;\n\tor.b32 $0, x, y;\n\t}",
            "=r,f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def store_f32x4_lamport(address: Int64, a, b, c, d, *, loc=None, ip=None) -> None:
    """Store four FP32 partials; the NaN word 0xFFFFFFFF is the empty-slot
    sentinel, so that one payload is sent as the canonical NaN."""
    body = "".join(
        f"mov.b32 w{i}, ${i + 1};\n\tsetp.eq.u32 p, w{i}, 0xFFFFFFFF;\n\t"
        f"selp.b32 w{i}, 0x7FFFFFFF, w{i}, p;\n\t"
        for i in range(4)
    )
    _ordered(
        "{\n\t.reg .pred p;\n\t.reg .b32 w0, w1, w2, w3;\n\t" + body
        + "st.global.v4.b32 [$0], {w0, w1, w2, w3};\n\t}",
        "l,f,f,f,f",
        (Int64(address), Float32(a), Float32(b), Float32(c), Float32(d)),
        loc,
        ip,
    )


@cute.jit
def quantize_e4m3x2_rn(lo: Float32, hi: Float32, inverse_bits: Uint32):
    inv = inverse_bits.bitcast(Float32)
    lo, hi = cute.arch.mul_packed_f32x2((lo, hi), (inv, inv), rnd="rn", ftz=False)
    return Uint16(
        prims.cvt_f32x2_to_f8x2(hi, lo, cutlass.Float8E4M3FN, rnd="rn", sat="satfinite")
    )



CLOB = False


def _op(text, cons, args, loc, ip, res=None):
    return _ordered(text, cons + (",~{memory}" if CLOB else ""), args, loc, ip, res)


@dsl_user_op
def ld64(a, *, loc=None, ip=None):
    return Int64(_op("ld.global.b64 $0, [$1];", "=l,l", (Int64(a),), loc, ip, T.i64()))


@dsl_user_op
def ld32(a, *, loc=None, ip=None):
    return Int32(_op("ld.global.b32 $0, [$1];", "=r,l", (Int64(a),), loc, ip, T.i32()))


@dsl_user_op
def ld_acq(a, *, loc=None, ip=None):
    return Int32(_op("ld.acquire.sys.global.b32 $0, [$1];", "=r,l", (Int64(a),), loc, ip, T.i32()))


@dsl_user_op
def ld_rlx(a, *, loc=None, ip=None):
    return Int32(_op("ld.relaxed.gpu.global.b32 $0, [$1];", "=r,l", (Int64(a),), loc, ip, T.i32()))


@dsl_user_op
def st32(a, v, *, loc=None, ip=None):
    _op("st.global.b32 [$0], $1;", "l,r", (Int64(a), Uint32(v)), loc, ip)


@dsl_user_op
def st8(a, v, *, loc=None, ip=None):
    _op("st.global.b8 [$0], $1;", "l,r", (Int64(a), Uint32(v)), loc, ip)


@dsl_user_op
def st_rel(a, v, *, loc=None, ip=None):
    _op("st.release.sys.global.b32 [$0], $1;", "l,r", (Int64(a), Int32(v)), loc, ip)


@dsl_user_op
def st_rel_gpu(a, v, *, loc=None, ip=None):
    _op("st.release.gpu.global.b32 [$0], $1;", "l,r", (Int64(a), Int32(v)), loc, ip)


@dsl_user_op
def fence_sys(*, loc=None, ip=None):
    _ordered("fence.acq_rel.sys;", "~{memory}", (), loc, ip)


@dsl_user_op
def fence_acq(*, loc=None, ip=None):
    _ordered("fence.acq_rel.gpu;", "~{memory}", (), loc, ip)


@dsl_user_op
def stv4(a, w0, w1, w2, w3, *, loc=None, ip=None):
    _op("st.global.v4.b32 [$0], {$1,$2,$3,$4};", "l,r,r,r,r", (Int64(a), Uint32(w0), Uint32(w1), Uint32(w2), Uint32(w3)), loc, ip)


@dsl_user_op
def mc4(a, w0, w1, w2, w3, *, loc=None, ip=None):
    _op("multimem.st.relaxed.sys.global.v4.bf16x2 [$0], {$1,$2,$3,$4};", "l,r,r,r,r",
        (Int64(a), Uint32(w0), Uint32(w1), Uint32(w2), Uint32(w3)), loc, ip)


@dsl_user_op
def mc1(a, w0, *, loc=None, ip=None):
    _op("multimem.st.relaxed.sys.global.b32 [$0], $1;", "l,r", (Int64(a), Uint32(w0)), loc, ip)


@dsl_user_op
def stv2(a, w0, w1, *, loc=None, ip=None):
    _op("st.global.v2.b32 [$0], {$1,$2};", "l,r,r", (Int64(a), Uint32(w0), Uint32(w1)), loc, ip)


@dsl_user_op
def stf(a, v, *, loc=None, ip=None):
    _op("st.global.f32 [$0], $1;", "l,f", (Int64(a), Float32(v)), loc, ip)


@dsl_user_op
def sts(a, v, *, loc=None, ip=None):
    _op("st.shared.b32 [$0], $1;", "r,r", (Int32(a), Uint32(v)), loc, ip)


@dsl_user_op
def sts8(a, v, *, loc=None, ip=None):
    _op("st.shared.b8 [$0], $1;", "r,r", (Int32(a), Uint32(v)), loc, ip)


@dsl_user_op
def lds(a, *, loc=None, ip=None):
    return Uint32(_op("ld.shared.b32 $0, [$1];", "=r,r", (Int32(a),), loc, ip, T.i32()))


@dsl_user_op
def lds4(a, *, loc=None, ip=None):
    r = _op("ld.shared.v4.b32 {$0,$1,$2,$3}, [$4];", "=r,=r,=r,=r,r", (Int32(a),), loc, ip,
            llvm.StructType.get_literal([T.i32()] * 4))
    return tuple(Uint32(llvm.extractvalue(T.i32(), r, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def any_sync(v, *, loc=None, ip=None):
    return Int32(_op("{\n\t.reg .pred p, q;\n\tsetp.ne.s32 p, $1, 0;\n\tvote.sync.any.pred q, p, 0xffffffff;\n\tselp.s32 $0, 1, 0, q;\n\t}",
                     "=r,r", (Int32(v),), loc, ip, T.i32()))


@dsl_user_op
def red_add(a, v, *, loc=None, ip=None):
    _op("red.relaxed.gpu.global.add.u32 [$0], $1;", "l,r", (Int64(a), Int32(v)), loc, ip)


@dsl_user_op
def mc_red(a, *, loc=None, ip=None):
    _op("multimem.red.release.sys.global.add.u32 [$0], 1;", "l", (Int64(a),), loc, ip)


@dsl_user_op
def red_rel(a, *, loc=None, ip=None):
    _op("red.release.sys.global.add.u32 [$0], 1;", "l", (Int64(a),), loc, ip)


@dsl_user_op
def ld_rlx_sys(a, *, loc=None, ip=None):
    return Int32(_op("ld.relaxed.sys.global.b32 $0, [$1];", "=r,l", (Int64(a),), loc, ip, T.i32()))


@dsl_user_op
def fence_acq_sys(*, loc=None, ip=None):
    _ordered("fence.acquire.sys;", "~{memory}", (), loc, ip)


@dsl_user_op
def wait_ge(a, w, *, loc=None, ip=None):
    """Spin until the counter at `a` has reached the target stored at `w`."""
    _ordered("{\n\t.reg .pred p;\n\t.reg .s32 v, t;\n\tld.global.cg.s32 t, [$1];\n"
             "L_w:\n\tld.acquire.sys.global.s32 v, [$0];\n\tsub.s32 v, v, t;\n\tsetp.lt.s32 p, v, 0;\n"
             "\t@p nanosleep.u32 32;\n\t@p bra L_w;\n\t}", "l,l,~{memory}", (Int64(a), Int64(w)), loc, ip)


@dsl_user_op
def sts_f(a, v, *, loc=None, ip=None):
    _ordered("st.shared.f32 [$0], $1;", "r,f,~{memory}", (Int32(a), Float32(v)), loc, ip)


@dsl_user_op
def wait_cnt(a, want, *, loc=None, ip=None):
    _ordered("{\n\t.reg .pred p;\n\t.reg .s32 v;\nL_w:\n\tld.relaxed.sys.global.s32 v, [$0];\n\tsub.s32 v, v, $1;\n\tsetp.lt.s32 p, v, 0;\n"
             "\t@p nanosleep.u32 64;\n\t@p bra L_w;\n\tld.acquire.sys.global.s32 v, [$0];\n\t}", "l,r,~{memory}", (Int64(a), Int32(want)), loc, ip)


def _sig_text(nf):
    return ("{\n\t.reg .pred p;\n\t.reg .u32 o;\n\tatom.acq_rel.gpu.global.add.u32 o, [$0], 1;\n"
            f"\tsetp.eq.u32 p, o, {nf - 1};\n\t@p st.global.u32 [$0], 0;\n\t@p multimem.red.release.sys.global.add.u32 [$1], {nf};\n\t}}")


@dsl_user_op
def sig_last(cnt, mc, text, *, loc=None, ip=None):
    _ordered(text, "l,l,~{memory}", (Int64(cnt), Int64(mc)), loc, ip)


def _pub4_text(tile, nf, W):
    # g56: sbuf [16 groups][tile] f32; butterfly xor 1,2,4,8 as in MegaMoE
    L = ["{", ".reg .pred p, q;", ".reg .f32 v<16>;", ".reg .s32 o, t, m;", ".reg .b64 ad, bd;",
         "setp.lt.s32 p, $4, $5;", "shl.b32 t, $4, 2;", "add.s32 m, $0, t;", "bar.sync 3, 128;", "@!p bra L_a;"]
    L += [f"ld.shared.f32 v{i}, [m+{i * tile * 4}];" for i in range(16)]
    for d in (1, 2, 4, 8):
        L += [f"add.rn.f32 v{i}, v{i}, v{i + d};" for i in range(0, 16, 2 * d)]
    L += ["mov.b32 o, v0;", "setp.eq.s32 q, o, -1;", "selp.b32 o, 0x7fffffff, o, q;",
          f"mul.wide.s32 ad, $4, {W * nf * 4};", "add.s64 ad, ad, $3;", "mul.wide.s32 bd, $6, 4;", "add.s64 ad, ad, bd;",
          "multimem.st.relaxed.sys.global.b32 [ad], o;", "L_a:", "bar.sync 3, 128;", "}"]
    return "\n\t".join(L)


def _pub_text(tile, nf, W, mode):
    if mode == 4:
        return _pub4_text(tile, nf, W)
    # $0 sbuf [4][tile] f32, $1 part [nf][tile] f32, $2 counter, $3 dst (row 0, this rank), $4 tid, $5 valid, $6 m_tile
    L = ["{", ".reg .pred p, q;", ".reg .f32 a, b;", ".reg .s32 o, t, m;", ".reg .b64 ad, bd;",
         "setp.lt.s32 p, $4, $5;", "shl.b32 t, $4, 2;", "add.s32 m, $0, t;", "bar.sync 3, 128;",
         "@!p bra L_a;", "ld.shared.f32 a, [m];"]
    for w in (1, 2, 3):
        L += [f"ld.shared.f32 b, [m+{w * tile * 4}];", "add.rn.f32 a, a, b;"]
    san = ["mov.b32 o, a;", "setp.eq.s32 q, o, -1;", "selp.b32 o, 0x7fffffff, o, q;"]
    if mode == 3:
        L += san + [f"mul.wide.s32 ad, $4, {W * nf * 4};", "add.s64 ad, ad, $3;", "mul.wide.s32 bd, $6, 4;", "add.s64 ad, ad, bd;",
                    "multimem.st.relaxed.sys.global.b32 [ad], o;", "L_a:", "bar.sync 3, 128;", "}"]
        return "\n\t".join(L)
    L += [f"mad.lo.s32 o, $6, {tile * 4}, t;", "cvt.s64.s32 bd, o;", "add.s64 bd, bd, $1;", "st.global.f32 [bd], a;",
          "L_a:", "bar.sync 3, 128;", "setp.eq.s32 q, $4, 0;",
          "@q atom.acq_rel.gpu.global.add.u32 o, [$2], 1;", f"@q st.shared.s32 [$0+{16 * tile}], o;",
          "bar.sync 3, 128;", f"ld.shared.s32 o, [$0+{16 * tile}];", f"setp.ne.s32 q, o, {nf - 1};", "@q bra L_e;",
          "@!p bra L_b;", "cvt.s64.s32 bd, t;", "add.s64 bd, bd, $1;", "ld.global.cg.f32 a, [bd];"]
    for k in range(1, nf):
        L += [f"ld.global.cg.f32 b, [bd+{k * tile * 4}];", "add.rn.f32 a, a, b;"]
    L += san + [f"mul.wide.s32 ad, $4, {W * 4};", "add.s64 ad, ad, $3;", "multimem.st.relaxed.sys.global.b32 [ad], o;",
                "L_b:", "setp.eq.s32 q, $4, 0;", "@q st.global.u32 [$2], 0;", "L_e:", "bar.sync 3, 128;", "}"]
    return "\n\t".join(L)


@dsl_user_op
def ssq_pub(sbuf, part, cnt, dst, tid, valid, mt, cfg, *, loc=None, ip=None):
    _ordered(cfg, "r,l,l,l,r,r,r,~{memory}",
             (Int32(sbuf), Int64(part), Int64(cnt), Int64(dst), Int32(tid), Int32(valid), Int32(mt)), loc, ip)


# Table of int64 parameters (one per launch):
#  0 y base (bf16 [rows, N2])      1 ssq base (f32 [rows, N2/32]) or unused
#  2 inter write base (xmode 1: multicast)   3 scale write base
#  4 first 128-channel block of this rank    5 flag/counter read base (local)
#  6 epoch pointer (xmode 0) or per-tile base counts (xmode > 0)   7 multicast counter base
#  8.. peer inter bases   40.. peer scale bases   72.. peer counter bases
#  104 v3 state  105 data barrier  106 local ssq partials  107 per-tile ssq arrivals  108 rank
# opt: 1 wait for input data before the first gather; 2 (diag) local intermediate, no wait; 4 (diag) no wait
#      8 one lane waits; 16 one signal per tile and rank; 64 skip repeated waits; 128 late claim
#      256 early dependent launch; 512 no evict hint; 1024 unconditional subtiles
# ssq: 2 publish per-row sums (reduced over this rank), 3 publish per 128 channels
T_PEER = 8
NFLAG = 32  # flags per tile, one per 128-channel block


class PersistentRoutedMoE:
    def __init__(self, tile=8, ab=6, acc=4, i1=512, n2=1024, k2=4096, ne=256, phase=0, xmode=0, npeer=1, ssq=0, lag=2, order=0, opt=0, mix=0):
        self.opt = opt
        self.mix = mix
        self.nq = 1 if ssq == 2 else n2 // 128
        self.tile, self.sub = tile, tile // 8
        self.i1, self.n2, self.k2, self.ne = i1, n2, k2, ne
        self.phase, self.xmode, self.npeer, self.ssq, self.order = phase, xmode, npeer, ssq, order
        self.cta_m, self.cta_n, self.cta_k = 128, tile, 256
        self.fc1_tiles = i1 // self.cta_m
        self.fc2_tiles = n2 // self.cta_m
        self.fc1_k_tiles = HIDDEN // self.cta_k
        self.fc2_k_tiles = k2 // self.cta_k
        self.sfb_bytes = k2 // 128 * 512
        self.num_ab_stage = ab
        self.num_acc_stage = acc
        self.tmem_cols = 128 if tile * acc + 64 <= 128 else 256 if tile * acc + 64 <= 256 else 512
        self.nflag = k2 // 128 if xmode else self.fc1_tiles
        self.gather_lag = lag
        self.first_epilogue_warp = 4
        self.sf_vec_size = 32
        self.cta_group = tcgen05.CtaGroup.ONE
        self.num_acc_tmem_cols = self.cta_n * self.num_acc_stage
        # Both scale tensors occupy a full 128-row atom in TMEM.
        self.scale_tmem_cols = 4 * (self.cta_k // self.sf_vec_size)
        assert self.num_acc_tmem_cols + 2 * self.scale_tmem_cols <= self.tmem_cols

    def _s2t_copy(self, smem: cute.Tensor, tmem: cute.Tensor):
        src, dst = cute.filter_zeros(smem), cute.filter_zeros(tmem)
        atom = cute.make_copy_atom(tcgen05.Cp4x32x128bOp(self.cta_group), self.sf_dtype)
        copy = tcgen05.make_s2t_copy(atom, dst)
        thread = copy.get_slice(0)
        desc = tcgen05.get_s2t_smem_desc_tensor(copy, thread.partition_S(src))
        return copy, desc, thread.partition_D(dst)

    @cute.jit
    def __call__(
        self,
        w1: cute.Tensor,
        s1: cute.Tensor,
        w2: cute.Tensor,
        s2: cute.Tensor,
        x: cute.Tensor,
        scales: cute.Tensor,
        intermediate: cute.Tensor,
        fc2_scales: cute.Tensor,
        destinations: cute.Tensor,
        num_tiles: cute.Tensor,
        expert_ids: cute.Tensor,
        row_limits: cute.Tensor,
        token_ids: cute.Tensor,
        job_counter: cute.Tensor,
        tile_counters: cute.Tensor,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.a_dtype = cutlass.Float4E2M1FN
        self.b_dtype = cutlass.Float8E4M3FN
        self.sf_dtype = cutlass.Float8E8M0FNU
        padded_rows = intermediate.shape[0]

        def weights(w, s, m, k):
            a = cute.make_tensor(
                cute.recast_ptr(w.iterator, dtype=self.a_dtype),
                cute.make_ordered_layout((m, k, self.ne), order=(1, 0, 2)),
            )
            sf = cute.make_tensor(
                cute.recast_ptr(s.iterator, dtype=self.sf_dtype),
                blockscaled_utils.tile_atom_to_shape_SF(a.shape, self.sf_vec_size),
            )
            return a, sf

        a1, sfa1 = weights(w1, s1, self.i1, HIDDEN)
        a2, sfa2 = weights(w2, s2, self.n2, self.k2)
        b = cute.make_tensor(
            cute.recast_ptr(intermediate.iterator, dtype=self.b_dtype),
            cute.make_ordered_layout((padded_rows, self.k2, 1), order=(1, 0, 2)),
        )
        # FC2 loads one 128-row scale atom per eight-row activation tile.
        sfb = cute.make_tensor(
            cute.recast_ptr(fc2_scales.iterator, dtype=self.sf_dtype),
            blockscaled_utils.tile_atom_to_shape_SF(
                (padded_rows // self.tile * 128, self.k2, 1),
                self.sf_vec_size,
            ),
        )
        scale_words = cute.make_tensor(
            cute.recast_ptr(scales.iterator, dtype=Uint32),
            cute.make_layout((x.shape[0], HIDDEN // 128), stride=(HIDDEN // 128, 1)),
        )
        a_major = LayoutEnum.from_tensor(a1).mma_major_mode()
        b_major = LayoutEnum.from_tensor(b).mma_major_mode()

        def make_mma(n):
            return sm100_utils.make_blockscaled_trivial_tiled_mma(
                self.a_dtype,
                self.b_dtype,
                a_major,
                b_major,
                self.sf_dtype,
                self.sf_vec_size,
                self.cta_group,
                (self.cta_m, n),
            )

        tiled_mma = make_mma(self.cta_n)
        tile_mnk = (self.cta_m, self.cta_n, self.cta_k)
        stages = self.num_ab_stage
        a_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, tile_mnk, cutlass.Int8, stages
        )
        b_staged = sm100_utils.make_smem_layout_b(
            tiled_mma, tile_mnk, self.b_dtype, stages
        )
        sfa_staged = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, tile_mnk, self.sf_vec_size, stages
        )
        # B scales use the whole 128-row atom even though only eight rows are live.
        tiled_mma_sfb = make_mma(128)
        sfb_shape = (self.cta_m, 128, self.cta_k)
        sfb_staged = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma_sfb, sfb_shape, self.sf_vec_size, stages
        )
        op = cpasync.CopyBulkTensorTileG2SOp()
        a_smem_layout = cute.slice_(a_staged, (None, None, None, 0))
        sfa_smem_layout = cute.slice_(sfa_staged, (None, None, None, 0))
        b_smem_layout = cute.slice_(b_staged, (None, None, None, 0))
        sfb_smem_layout = cute.slice_(sfb_staged, (None, None, None, 0))

        def weight_tma(a, sf):
            atom, tensor = cute.nvgpu.make_tiled_tma_atom_A(
                op,
                a,
                a_smem_layout,
                tile_mnk,
                tiled_mma,
                internal_type=cutlass.Int8,
            )
            sf_atom, scales = cute.nvgpu.make_tiled_tma_atom_A(
                op,
                sf,
                sfa_smem_layout,
                tile_mnk,
                tiled_mma,
                internal_type=cutlass.Int16,
            )
            return atom, tensor, sf_atom, scales

        tma_atom_b, tma_b = cute.nvgpu.make_tiled_tma_atom_B(
            op, b, b_smem_layout, tile_mnk, tiled_mma
        )
        tma_atom_sfb, tma_sfb = cute.nvgpu.make_tiled_tma_atom_B(
            op,
            sfb,
            sfb_smem_layout,
            sfb_shape,
            tiled_mma_sfb,
            internal_type=cutlass.Int16,
        )
        self.tma_bytes_a = cute.size_in_bytes(
            self.a_dtype, a_smem_layout
        ) + cute.size_in_bytes(self.sf_dtype, sfa_smem_layout)
        self.tma_bytes_b = cute.size_in_bytes(
            self.b_dtype, b_smem_layout
        ) + cute.size_in_bytes(self.sf_dtype, sfb_smem_layout)
        self.fused_kernel(
            tiled_mma,
            tiled_mma_sfb,
            weight_tma(a1, sfa1),
            weight_tma(a2, sfa2),
            (tma_atom_b, tma_b, tma_atom_sfb, tma_sfb),
            (num_tiles, expert_ids, row_limits, token_ids),
            (destinations, intermediate, fc2_scales),
            (x, scale_words),
            job_counter,
            tile_counters,
            (a_staged, b_staged, sfa_staged, sfb_staged),
        ).launch(
            grid=(ctas, 1, 1),
            block=(256, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def fused_kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        fc1_weights: tuple,
        fc2_weights: tuple,
        fc2_inputs: tuple,
        routing: tuple,
        outputs: tuple,
        fc1_inputs: tuple,
        job_counter: cute.Tensor,
        tile_counters: cute.Tensor,
        smem_layouts: tuple,
    ):
        tma_atom_a1, mA1, tma_atom_sfa1, mSFA1 = fc1_weights
        tma_atom_a2, mA2, tma_atom_sfa2, mSFA2 = fc2_weights
        tma_atom_b, mB, tma_atom_sfb, mSFB = fc2_inputs
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        if warp_idx == 0:
            for atom in (
                tma_atom_a1,
                tma_atom_sfa1,
                tma_atom_a2,
                tma_atom_sfa2,
                tma_atom_b,
                tma_atom_sfb,
            ):
                cpasync.prefetch_descriptor(atom)

        ab_stages = self.num_ab_stage
        acc_stages = self.num_acc_stage

        @cute.struct
        class SharedStorage:
            ab_pipeline_bars: cute.struct.MemRange[Int64, ab_stages * 2]
            acc_pipeline_bars: cute.struct.MemRange[Int64, acc_stages * 2]
            tmem_base_ptr: Int32
            queue_full: cute.struct.MemRange[Int64, WORK_STAGES]
            queue_empty: cute.struct.MemRange[Int64, WORK_STAGES]
            jobs: cute.struct.MemRange[Int32, WORK_STAGES]

        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        work_queue = (
            cute.make_tensor(storage.jobs.data_ptr(), cute.make_layout(WORK_STAGES)),
            storage.queue_full.data_ptr(),
            storage.queue_empty.data_ptr(),
        )
        ab_pipeline = PipelineAsync.create(
            barrier_storage=storage.ab_pipeline_bars.data_ptr(),
            num_stages=ab_stages,
            producer_group=CooperativeGroup(Agent.Thread, 2),
            consumer_group=CooperativeGroup(Agent.Thread),
            defer_sync=True,
        )
        ab_full_bar = ab_pipeline.sync_object_full.barrier_storage
        ab_empty_bar = ab_pipeline.sync_object_empty.barrier_storage
        acc_pipeline = PipelineUmmaAsync.create(
            barrier_storage=storage.acc_pipeline_bars.data_ptr(),
            num_stages=acc_stages,
            producer_group=CooperativeGroup(Agent.Thread),
            consumer_group=CooperativeGroup(Agent.Thread, 128),
            defer_sync=True,
        )
        if warp_idx == 0:
            with cute.arch.elect_one():
                for j in cutlass.range_constexpr(WORK_STAGES):
                    cute.arch.mbarrier_init(work_queue[1] + j, 1)
                    # The activation warp, MMA warp and four epilogue warps.
                    cute.arch.mbarrier_init(work_queue[2] + j, 6)
        pipeline_init_arrive(cluster_shape_mn=None, is_relaxed=True)
        pipeline_init_wait(cluster_shape_mn=None)
        a, b, sfa, sfb = smem_layouts
        sA = smem.allocate_tensor(cutlass.Int8, a.outer, 128, a.inner)
        sB = smem.allocate_tensor(self.b_dtype, b.outer, 128, b.inner)
        sSFA = smem.allocate_tensor(self.sf_dtype, sfa, 128)
        sSFB = smem.allocate_tensor(self.sf_dtype, sfb, 128)
        sbuf = smem.allocate_tensor(Int32, cute.make_layout((self.tile * 34) if self.xmode else 4), 16)

        # The first job is claimed too, not fixed per CTA: every resident CTA
        # could otherwise wait in FC2 for a producer that isn't scheduled. This
        # claim doesn't need the routing. A second one here would give each CTA
        # two neighbouring jobs, which is slower with few tiles.
        first_job = Int32(0)
        if tidx == 0:
            first_job = cute.arch.atomic_add(job_counter.iterator, Int32(1))
        # Routing determines both the live queue length and the expert IDs.
        cute.arch.griddepcontrol_wait()
        num_tiles, expert_ids, row_limits, token_ids = routing
        tiles = num_tiles[0]
        fc1_jobs = tiles * self.fc1_tiles
        total_jobs = fc1_jobs + tiles * self.fc2_tiles
        if cutlass.const_expr(self.phase == 1):
            total_jobs = fc1_jobs
        if cutlass.const_expr(self.phase == 2):
            fc1_jobs = tiles * 0
            total_jobs = tiles * self.fc2_tiles
        thr_mma = tiled_mma.get_slice(Int32(0))
        tmem_addr = storage.tmem_base_ptr.ptr
        acc_shape = tiled_mma.partition_shape_C((self.cta_m, self.cta_n))
        acc_layout = tiled_mma.make_fragment_C(
            cute.append(acc_shape, self.num_acc_stage)
        ).layout

        def partition(atom, tensor, smem_tensor, shape, partition_operand):
            tile = cute.local_tile(tensor, shape, (None, None, None))
            return cpasync.tma_partition(
                atom,
                0,
                cute.make_layout(1),
                cute.group_modes(smem_tensor, 0, 3),
                cute.group_modes(partition_operand(tile), 0, 3),
            )

        if warp_idx == 0:
            mk = self.cta_m, self.cta_k
            tAsA, tAgA1 = partition(tma_atom_a1, mA1, sA, mk, thr_mma.partition_A)
            _, tAgA2 = partition(tma_atom_a2, mA2, sA, mk, thr_mma.partition_A)
            tAsSFA, tAgSFA1 = partition(
                tma_atom_sfa1, mSFA1, sSFA, mk, thr_mma.partition_A
            )
            _, tAgSFA2 = partition(tma_atom_sfa2, mSFA2, sSFA, mk, thr_mma.partition_A)
            self.weight_warp(
                first_job,
                work_queue,
                expert_ids,
                fc1_jobs,
                total_jobs,
                job_counter,
                ab_full_bar,
                ab_empty_bar,
                (tma_atom_a1, tAgA1, tma_atom_sfa1, cute.filter_zeros(tAgSFA1)),
                (tma_atom_a2, tAgA2, tma_atom_sfa2, cute.filter_zeros(tAgSFA2)),
                tAsA,
                cute.filter_zeros(tAsSFA),
            )
        elif warp_idx == 1:
            nk = self.cta_n, self.cta_k
            tBsB, tBgB = partition(tma_atom_b, mB, sB, nk, thr_mma.partition_B)
            tBsSFB, tBgSFB = partition(
                tma_atom_sfb,
                mSFB,
                sSFB,
                (128, self.cta_k),
                tiled_mma_sfb.get_slice(Int32(0)).partition_B,
            )
            self.activation_warp(
                (tma_atom_b, tBsB, tBgB),
                (tma_atom_sfb, cute.filter_zeros(tBsSFB), cute.filter_zeros(tBgSFB)),
                sB,
                sSFB,
                ab_full_bar,
                ab_empty_bar,
                row_limits,
                token_ids,
                fc1_inputs,
                tile_counters,
                work_queue,
                fc1_jobs,
                outputs[0],
            )
        elif warp_idx == 2:
            # Only the MMA and epilogue warps need the published TMEM address.
            cute.arch.barrier(barrier_id=BAR_TMEM_ALLOC, number_of_threads=32 + 128)
            tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_addr)
            tCtAcc_base = cute.make_tensor(tmem_ptr, acc_layout)
            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            tCtSFA = cute.make_tensor(
                cute.recast_ptr(tmem_ptr + self.num_acc_tmem_cols, dtype=self.sf_dtype),
                blockscaled_utils.make_tmem_layout_sfa(
                    tiled_mma,
                    tiled_mma.shape_mnk,
                    self.sf_vec_size,
                    cute.slice_(sSFA.layout, (None, None, None, 0)),
                ),
            )
            tCtSFB = cute.make_tensor(
                cute.recast_ptr(
                    tmem_ptr + self.num_acc_tmem_cols + self.scale_tmem_cols,
                    dtype=self.sf_dtype,
                ),
                blockscaled_utils.make_tmem_layout_sfb(
                    tiled_mma,
                    tiled_mma.shape_mnk,
                    self.sf_vec_size,
                    cute.slice_(sSFB.layout, (None, None, None, 0)),
                ),
            )
            copy_sfa, tCsSFA_s2t, tCtSFA_s2t = self._s2t_copy(sSFA, tCtSFA)
            copy_sfb, tCsSFB_s2t, tCtSFB_s2t = self._s2t_copy(sSFB, tCtSFB)
            ab_state = make_pipeline_state(PipelineUserType.Consumer, self.num_ab_stage)
            acc_state = make_pipeline_state(
                PipelineUserType.Producer, self.num_acc_stage
            )
            queue_read = make_pipeline_state(PipelineUserType.Consumer, WORK_STAGES)
            job = self.read_work(work_queue, queue_read.index, queue_read.phase)
            queue_read.advance()
            while job >= 0:
                k_tiles = Int32(self.fc2_k_tiles)
                if job < fc1_jobs:
                    k_tiles = Int32(self.fc1_k_tiles)
                acc_pipeline.producer_acquire(acc_state)
                tCtAcc = tCtAcc_base[(None, None, None, acc_state.index)]
                for k_tile in cutlass.range(k_tiles, unroll=1):
                    cute.arch.mbarrier_wait(
                        ab_full_bar + ab_state.index, ab_state.phase
                    )
                    cute.copy(
                        copy_sfa,
                        tCsSFA_s2t[(None, None, None, None, ab_state.index)],
                        tCtSFA_s2t,
                    )
                    cute.copy(
                        copy_sfb,
                        tCsSFB_s2t[(None, None, None, None, ab_state.index)],
                        tCtSFB_s2t,
                    )
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                    cute.gemm(
                        tiled_mma,
                        tCtAcc,
                        [tCrA[(None, None, None, ab_state.index)], tCtSFA],
                        [tCrB[(None, None, None, ab_state.index)], tCtSFB],
                        tCtAcc,
                    )
                    with cute.arch.elect_one():
                        tcgen05.commit(
                            ab_empty_bar + ab_state.index, None, self.cta_group
                        )
                    ab_state.advance()
                acc_pipeline.producer_commit(acc_state)
                acc_state.advance()
                job = self.read_work(work_queue, queue_read.index, queue_read.phase)
                queue_read.advance()
        elif warp_idx >= self.first_epilogue_warp:
            if warp_idx == self.first_epilogue_warp:
                cute.arch.alloc_tmem(self.tmem_cols, tmem_addr)
                cute.arch.relinquish_tmem_alloc_permit()
            cute.arch.barrier(barrier_id=BAR_TMEM_ALLOC, number_of_threads=32 + 128)
            tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_addr)
            self.epilogue(
                tidx - 32 * self.first_epilogue_warp,
                cute.make_tensor(tmem_ptr, acc_layout),
                acc_pipeline,
                tiled_mma,
                row_limits,
                outputs,
                tile_counters,
                work_queue,
                fc1_jobs,
                Int32(sbuf.iterator.toint()),
            )

        # All four epilogue warps must finish reading TMEM before its owner frees it.
        cute.arch.barrier()
        if warp_idx == self.first_epilogue_warp:
            tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_addr)
            cute.arch.dealloc_tmem(tmem_ptr, self.tmem_cols)

    @cute.jit
    def reorder(self, j: Int32, fc1_jobs: Int32, total_jobs: Int32) -> Int32:
        # Issue the first mix/8 of FC1, then alternate the rest of FC1 with FC2 of that part.
        out = j
        if cutlass.const_expr(self.mix > 0):
            n = fc1_jobs // self.fc1_tiles
            h = (n * self.mix) // 8
            a = h * self.fc1_tiles
            rest = fc1_jobs - a
            span = rest + h * self.fc2_tiles
            if (j >= a) & (j < a + span) & (rest > 0):
                k = j - a
                step = span // rest
                q = k // step
                r = k - q * step
                if (r == 0) & (q < rest):
                    out = a + q
                else:
                    before = cutlass.min(q + 1, rest)
                    out = fc1_jobs + k - before
        return out

    @cute.jit
    def routing_tile(self, job: Int32, fc1_jobs: Int32, total_jobs: Int32) -> Int32:
        tile = Int32(0)
        if job < fc1_jobs:
            tile = job // self.fc1_tiles
        elif job < total_jobs:
            tile = (job - fc1_jobs) // self.fc2_tiles
        return tile

    @cute.jit
    def load_weights(self, weights, coord, stage, destination):
        ab_full_bar, ab_empty_bar, tAsA, tAsSFA = destination
        atom, gA, sf_atom, gSFA = weights
        cute.arch.mbarrier_wait(ab_empty_bar + stage.index, stage.phase)
        full = ab_full_bar + stage.index
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(full, self.tma_bytes_a)
        if cutlass.const_expr(self.opt & 512):
            cute.copy(atom, gA[coord], tAsA[(None, stage.index)], tma_bar_ptr=full)
        else:
            cute.copy(atom, gA[coord], tAsA[(None, stage.index)], tma_bar_ptr=full, cache_policy=Int64(EVICT_FIRST))
        cute.copy(
            sf_atom,
            gSFA[coord],
            tAsSFA[(None, stage.index)],
            tma_bar_ptr=full,
            cache_policy=Int64(EVICT_FIRST),
        )

    @cute.jit
    def weight_warp(
        self,
        first_job: Int32,
        work_queue: tuple,
        expert_ids: cute.Tensor,
        fc1_jobs: Int32,
        total_jobs: Int32,
        job_counter: cute.Tensor,
        ab_full_bar: cute.Pointer,
        ab_empty_bar: cute.Pointer,
        fc1_weights: tuple,
        fc2_weights: tuple,
        tAsA: cute.Tensor,
        tAsSFA: cute.Tensor,
    ):
        jobs, queue_full, queue_empty = work_queue
        lane = cute.arch.lane_idx()
        destination = ab_full_bar, ab_empty_bar, tAsA, tAsSFA
        state = make_pipeline_state(PipelineUserType.Producer, self.num_ab_stage)
        queue_write = make_pipeline_state(PipelineUserType.Producer, WORK_STAGES)
        job = self.reorder(cute.arch.shuffle_sync(first_job, 0), fc1_jobs, total_jobs)
        expert = expert_ids[self.routing_tile(job, fc1_jobs, total_jobs)]
        claimed_job = Int32(0)
        if lane == 0:
            claimed_job = cute.arch.atomic_add(job_counter.iterator, Int32(1))
        while job < total_jobs:
            next_job = self.reorder(cute.arch.shuffle_sync(claimed_job, 0), fc1_jobs, total_jobs)
            if cutlass.const_expr(not (self.opt & 128)):
                if lane == 0:
                    claimed_job = cute.arch.atomic_add(job_counter.iterator, Int32(1))
            next_expert = expert_ids[self.routing_tile(next_job, fc1_jobs, total_jobs)]
            cute.arch.mbarrier_wait(queue_empty + queue_write.index, queue_write.phase)
            if lane == 0:
                jobs[queue_write.index] = job
                cute.arch.mbarrier_arrive(queue_full + queue_write.index)
            queue_write.advance()
            if job < fc1_jobs:
                m_tile = job % self.fc1_tiles
                for k_tile in cutlass.range(self.fc1_k_tiles, unroll=1):
                    self.load_weights(
                        fc1_weights, (None, m_tile, k_tile, expert), state, destination
                    )
                    state.advance()
            else:
                m_tile = (job - fc1_jobs) % self.fc2_tiles
                for k_tile in cutlass.range(self.fc2_k_tiles, unroll=1):
                    self.load_weights(
                        fc2_weights, (None, m_tile, k_tile, expert), state, destination
                    )
                    state.advance()
            if cutlass.const_expr(self.opt & 128):
                if lane == 0:
                    claimed_job = cute.arch.atomic_add(job_counter.iterator, Int32(1))
            job = next_job
            expert = next_expert
        # Each CTA claims once per job it runs and twice more. The last claim
        # of all resets the counter for the next launch.
        if cutlass.const_expr(self.opt & 256):
            cute.arch.griddepcontrol_launch_dependents()
        last_claim = total_jobs + 2 * cute.arch.grid_dim()[0] - 1
        if (lane == 0) & (claimed_job == last_claim):
            cute.arch.store(job_counter.iterator, Int32(0))
        cute.arch.mbarrier_wait(queue_empty + queue_write.index, queue_write.phase)
        if lane == 0:
            jobs[queue_write.index] = Int32(-1)
            cute.arch.mbarrier_arrive(queue_full + queue_write.index)
        # The shared sender can start setup. Its wait keeps the reduction
        # behind the last FC2 stores.
        cute.arch.griddepcontrol_launch_dependents()
        for _ in cutlass.range(self.num_ab_stage, unroll=1):
            cute.arch.mbarrier_wait(ab_empty_bar + state.index, state.phase)
            state.advance()

    @cute.jit
    def read_work(self, work_queue: tuple, index: Int32, phase: Int32) -> Int32:
        # Keep the state advance in the caller so CuTe carries it across iterations.
        jobs, queue_full, queue_empty = work_queue
        cute.arch.mbarrier_wait(queue_full + index, phase)
        job = jobs[index]
        # All lanes must read the job before lane 0 returns the slot.
        cute.arch.sync_warp()
        if cute.arch.lane_idx() == 0:
            cute.arch.mbarrier_arrive(queue_empty + index)
        return job

    @cute.jit
    def activation_warp(
        self,
        activation: tuple,
        scales: tuple,
        sB: cute.Tensor,
        sSFB: cute.Tensor,
        ab_full_bar: cute.Pointer,
        ab_empty_bar: cute.Pointer,
        row_limits: cute.Tensor,
        token_ids: cute.Tensor,
        fc1_inputs: tuple,
        tile_counters: cute.Tensor,
        work_queue: tuple,
        fc1_jobs: Int32,
        tab: cute.Tensor,
    ):
        tma_atom_b, tBsB, tBgB = activation
        tbase = Int64(tab.iterator.toint())
        fbase = ld64(tbase + 40)
        ebase = ld64(tbase + 48)
        epoch = ld32(ebase)
        if cutlass.const_expr(self.opt & 1):
            wait_ge(ld64(tbase + 105 * 8), ld64(tbase + 104 * 8) + 16)
        seen = Int32(-1)
        tma_atom_sfb, tBsSFB, tBgSFB = scales
        inputs, scale_words = fc1_inputs
        lane = cute.arch.lane_idx()
        stages = self.num_ab_stage
        gather_lag = self.gather_lag
        row_bytes = self.cta_k
        chunks = row_bytes // 16
        atoms = self.cta_k // 128
        b_stage_bytes = self.cta_n * row_bytes
        sf_stage_bytes = 512 * atoms
        per_lane = self.cta_n * chunks // 32
        sf_per_lane = cute.ceil_div(self.cta_n * atoms, 32)
        input_rows = cute.make_rmem_tensor((per_lane,), Int32)
        scale_rows = cute.make_rmem_tensor((sf_per_lane,), Int32)
        k_bytes = HIDDEN
        k_words = HIDDEN // 128
        state = make_pipeline_state(PipelineUserType.Producer, stages)
        queue_read = make_pipeline_state(PipelineUserType.Consumer, WORK_STAGES)
        groups_issued = Int32(0)
        job = self.read_work(work_queue, queue_read.index, queue_read.phase)
        queue_read.advance()
        self.gather_rows(input_rows, scale_rows, job, fc1_jobs, row_limits, token_ids)
        while job >= 0:
            if job < fc1_jobs:
                for k_tile in cutlass.range(self.fc1_k_tiles, unroll=1):
                    cute.arch.mbarrier_wait(ab_empty_bar + state.index, state.phase)
                    for j in cutlass.range_constexpr(sf_per_lane):
                        u = lane + 32 * j
                        if scale_rows[j] >= 0:
                            r = u // atoms
                            atom = u - r * atoms
                            gather(
                                sSFB.iterator
                                + state.index * sf_stage_bytes
                                + atom * 512
                                + r * 16,
                                scale_words.iterator
                                + scale_rows[j] * k_words
                                + k_tile * atoms
                                + atom,
                                4,
                            )
                    for j in cutlass.range_constexpr(per_lane):
                        if input_rows[j] >= 0:
                            u = lane + 32 * j
                            r = u // chunks
                            c = u - r * chunks
                            # Explicit 128-byte swizzling lets ptxas hoist the shifts
                            # out of the K loop. Keep the resulting pointer unswizzled.
                            linear = (
                                sB.iterator.toint()
                                + state.index * b_stage_bytes
                                + (c // 8) * (self.cta_n * 128)
                                + r * 128
                                + (c % 8) * 16
                            )
                            gather(
                                cute.make_ptr(
                                    sB.iterator.dtype,
                                    linear ^ (((linear >> 7) & 7) << 4),
                                    cute.AddressSpace.smem,
                                    assumed_align=16,
                                ),
                                inputs.iterator
                                + input_rows[j] * k_bytes
                                + k_tile * row_bytes
                                + c * 16,
                                16,
                            )
                    cute.arch.cp_async_commit_group()
                    if groups_issued >= gather_lag:
                        cute.arch.cp_async_wait_group(gather_lag)
                        # MMA reads the gathered activations through the async proxy.
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            stage = (state.index + stages - gather_lag) % stages
                            cute.arch.mbarrier_arrive(ab_full_bar + stage)
                    groups_issued += 1
                    state.advance()
            else:
                n_tile = (job - fc1_jobs) // self.fc2_tiles
                if cutlass.const_expr(self.phase != 2 and self.xmode != 0 and (self.opt & 72) and not (self.opt & 6)):
                    if n_tile != seen:
                        if cute.arch.lane_idx() == 0:
                            wait_cnt(fbase + Int64(n_tile) * 4, ld32(ebase + Int64(n_tile) * 4) + self.nflag)
                        cute.arch.sync_warp()
                        cute.arch.fence_proxy("async.global")
                    if cutlass.const_expr(self.opt & 64):
                        seen = n_tile
                if cutlass.const_expr(self.phase != 2 and self.xmode != 0 and not (self.opt & 78)):
                    fa = fbase + Int64(n_tile) * 4
                    want = ld32(ebase + Int64(n_tile) * 4) + self.nflag
                    if cutlass.const_expr(self.order & 32):
                        while ld_rlx_sys(fa) - want < 0:
                            prims.nanosleep(64)
                        ld_acq(fa)
                    else:
                        while ld_acq(fa) - want < 0:
                            prims.nanosleep(64)
                    cute.arch.fence_proxy("async.global")
                if cutlass.const_expr(self.phase != 2 and self.xmode == 0 and not (self.order & 16)):
                    fc1_done = tile_counters.iterator + n_tile
                    count = cute.arch.load(fc1_done, Int32, sem="acquire", scope="gpu")
                    while count < self.fc1_tiles:
                        prims.nanosleep(100)
                        count = cute.arch.load(fc1_done, Int32, sem="acquire", scope="gpu")
                    cute.arch.fence_proxy("async.global")
                for k_tile in cutlass.range(self.fc2_k_tiles, unroll=1):
                    cute.arch.mbarrier_wait(ab_empty_bar + state.index, state.phase)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            ab_full_bar + state.index, self.tma_bytes_b
                        )
                    cute.copy(
                        tma_atom_b,
                        tBgB[(None, n_tile, k_tile, 0)],
                        tBsB[(None, state.index)],
                        tma_bar_ptr=ab_full_bar + state.index,
                    )
                    cute.copy(
                        tma_atom_sfb,
                        tBgSFB[(None, n_tile, k_tile, 0)],
                        tBsSFB[(None, state.index)],
                        tma_bar_ptr=ab_full_bar + state.index,
                    )
                    state.advance()
            next_job = self.read_work(work_queue, queue_read.index, queue_read.phase)
            queue_read.advance()
            if job < fc1_jobs:
                if next_job >= 0 and next_job < fc1_jobs:
                    self.gather_rows(
                        input_rows,
                        scale_rows,
                        next_job,
                        fc1_jobs,
                        row_limits,
                        token_ids,
                    )
                else:
                    # FC2 may depend on our own last FC1 tile.
                    if cutlass.const_expr(self.mix > 0):
                        groups_issued = Int32(0)
                    cute.arch.cp_async_wait_group(0)
                    for j in cutlass.range_constexpr(gather_lag):
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            stage = (state.index + stages - gather_lag + j) % stages
                            cute.arch.mbarrier_arrive(ab_full_bar + stage)
            else:
                if cutlass.const_expr(self.mix > 0):
                    if next_job >= 0 and next_job < fc1_jobs:
                        self.gather_rows(input_rows, scale_rows, next_job, fc1_jobs, row_limits, token_ids)
            job = next_job
        for _ in cutlass.range(stages, unroll=1):
            cute.arch.mbarrier_wait(ab_empty_bar + state.index, state.phase)
            state.advance()

    @cute.jit
    def gather_rows(self, input_rows, scale_rows, job, fc1_jobs, row_limits, token_ids):
        lane = cute.arch.lane_idx()
        chunks = self.cta_k // 16
        atoms = self.cta_k // 128
        for j in cutlass.range_constexpr(cute.size(input_rows)):
            input_rows[j] = Int32(-1)
        for j in cutlass.range_constexpr(cute.size(scale_rows)):
            scale_rows[j] = Int32(-1)
        if job >= 0 and job < fc1_jobs:
            n_tile = job // self.fc1_tiles
            row0 = n_tile * self.cta_n
            limit = row_limits[n_tile]
            for j in cutlass.range_constexpr(cute.size(input_rows)):
                r = (lane + 32 * j) // chunks
                row = token_ids[row0 + r]
                if row0 + r < limit:
                    input_rows[j] = row
            for j in cutlass.range_constexpr(cute.size(scale_rows)):
                u = lane + 32 * j
                r = u // atoms
                if u < self.cta_n * atoms:
                    row = token_ids[row0 + r]
                    if row0 + r < limit:
                        scale_rows[j] = row

    @cute.jit
    def epilogue(
        self,
        epi_tid: Int32,
        tCtAcc_base: cute.Tensor,
        acc_pipeline,
        tiled_mma: cute.TiledMma,
        row_limits: cute.Tensor,
        outputs: tuple,
        tile_counters: cute.Tensor,
        work_queue: tuple,
        fc1_jobs: Int32,
        sbuf: Int32,
    ):
        TILE = self.tile
        SUB = self.sub
        copy_atom_t2r = sm100_utils.get_tmem_load_op(
            (self.cta_m, 8, self.cta_k), LayoutEnum.COL_MAJOR, cutlass.BFloat16, Float32, (self.cta_m, 8), False)
        tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tCtAcc_base[((None, None), 0, 0, 0)])
        thr_copy_t2r = tiled_copy_t2r.get_slice(epi_tid)
        tDtAcc_base = thr_copy_t2r.partition_S(tCtAcc_base[((None, None), 0, 0, None)])
        coord_c = cute.make_identity_tensor((HIDDEN, row_limits.shape[0] * TILE, 1))
        tCcC = tiled_mma.get_slice(Int32(0)).partition_C(cute.local_tile(coord_c, (self.cta_m, self.cta_n), (None, None, None)))
        tDcC_all = thr_copy_t2r.partition_D(tCcC[((None, None), 0, 0, None, None, None)])
        tDrAcc = cute.make_rmem_tensor(tDcC_all[(None, None, None, 0, 0, 0)].shape, Float32)
        assert cute.size(tDrAcc) == TILE
        tab, inter, sc = outputs
        tbase = Int64(tab.iterator.toint())
        ybase = ld64(tbase)
        qbase = ld64(tbase + 8)
        ibase = ld64(tbase + 16)
        cbase = ld64(tbase + 24)
        blk0 = Int32(ld64(tbase + 32))
        fbase = ld64(tbase + 40)
        epoch = ld32(ld64(tbase + 48))
        mcnt = ld64(tbase + 56)
        pbase = ld64(tbase + 106 * 8)
        abase = ld64(tbase + 107 * 8)
        dbase = Int64(0)
        if cutlass.const_expr(self.ssq >= 2):
            dbase = ld64(ld64(tbase + 104 * 8) + 32) + ld64(tbase + 108 * 8) * (4 * self.nq)
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx()) - self.first_epilogue_warp
        lbase = Int64(row_limits.iterator.toint())
        state = make_pipeline_state(PipelineUserType.Consumer, self.num_acc_stage)
        queue_read = make_pipeline_state(PipelineUserType.Consumer, WORK_STAGES)
        job = self.read_work(work_queue, queue_read.index, queue_read.phase)
        queue_read.advance()
        while job >= 0:
            n_tile = (job - fc1_jobs) // self.fc2_tiles
            m_tile = (job - fc1_jobs) % self.fc2_tiles
            if job < fc1_jobs:
                n_tile = job // self.fc1_tiles
                m_tile = job % self.fc1_tiles
            valid = ld32(lbase + Int64(n_tile) * 4) - n_tile * TILE
            acc_pipeline.consumer_wait(state)
            cute.copy(tiled_copy_t2r, tDtAcc_base[(None, None, None, state.index)], tDrAcc)
            cute.arch.fence_view_async_tmem_load()
            acc_pipeline.consumer_release(state)
            state.advance()
            if job < fc1_jobs:
                blk = blk0 + m_tile
                ia = ibase + Int64(n_tile * TILE) * self.k2 + Int64(blk * 128 + warp * 32 + (lane // 4) * 4)
                ca = cbase + Int64(n_tile) * self.sfb_bytes + Int64(blk * 512 + warp)
                for u in cutlass.range_constexpr(SUB):
                    if cutlass.const_expr(u == 0 or self.opt & 1024):
                        self.store_fc1(tDrAcc, ia, ca, sbuf, valid, u)
                    else:
                        if valid > 8 * u:
                            self.store_fc1(tDrAcc, ia, ca, sbuf, valid, u)
                cute.arch.barrier(barrier_id=BAR_FC1_STORE, number_of_threads=128)
                if cutlass.const_expr(self.xmode != 0):
                    self.push(sbuf, tbase, ibase, cbase, n_tile, blk, valid, epi_tid)
                    cute.arch.barrier(barrier_id=BAR_FC1_STORE, number_of_threads=128)
                    if cutlass.const_expr(self.phase != 1):
                        if cutlass.const_expr(self.xmode == 1):
                            if cutlass.const_expr(self.opt & 16):
                                if epi_tid == 0:
                                    sig_last(ld64(tbase + 109 * 8) + Int64(n_tile) * 4, mcnt + Int64(n_tile) * 4, _sig_text(self.fc1_tiles))
                            elif cutlass.const_expr(not (self.opt & 6)):
                                if epi_tid == 0:
                                    mc_red(mcnt + Int64(n_tile) * 4)
                        else:
                            if epi_tid < self.npeer:
                                pf = ld64(tbase + Int64((T_PEER + 64) * 8) + Int64(epi_tid) * 8)
                                red_rel(pf + Int64(n_tile) * 4)
                else:
                    if cutlass.const_expr(self.phase != 1 and not (self.order & 16)):
                        if epi_tid == 0:
                            cute.arch.fence_proxy("async.global")
                            cute.arch.red(tile_counters.iterator + n_tile, Uint32(1), op="add", dtype="u32", sem="release", scope="gpu")
            else:
                off = ybase + Int64(n_tile * TILE + (lane % 4) * 2) * (2 * self.n2) + Int64(m_tile * 256 + warp * 64 + (lane // 4) * 8)
                qoff = qbase + Int64(n_tile * TILE + (lane % 4) * 2) * (self.n2 // 8) + Int64(m_tile * 16 + warp * 4)
                v = valid - (lane % 4) * 2
                if cutlass.const_expr(self.ssq == 4):
                    soff = sbuf + ((warp * 4 + lane // 8) * TILE + (lane % 4) * 2) * 4
                    for u in cutlass.range_constexpr(SUB):
                        if valid > 8 * u:
                            self.store_fc2x(tDrAcc, off, soff, v, u)
                    ssq_pub(sbuf, pbase, abase,
                            dbase + Int64(n_tile) * (TILE * self.npeer * self.nq * 4), epi_tid, valid, m_tile,
                            _pub_text(TILE, self.fc2_tiles, self.npeer, self.ssq))
                elif cutlass.const_expr(self.ssq >= 2):
                    soff = sbuf + (warp * TILE + (lane % 4) * 2) * 4
                    for u in cutlass.range_constexpr(SUB):
                        if cutlass.const_expr(u == 0 or self.opt & 1024):
                            self.store_fc2s(tDrAcc, off, soff, v, u)
                        else:
                            if valid > 8 * u:
                                self.store_fc2s(tDrAcc, off, soff, v, u)
                    ssq_pub(sbuf, pbase + Int64(n_tile) * (self.fc2_tiles * TILE * 4), abase + Int64(n_tile) * 4,
                            dbase + Int64(n_tile) * (TILE * self.npeer * self.nq * 4), epi_tid, valid, m_tile,
                            _pub_text(TILE, self.fc2_tiles, self.npeer, self.ssq))
                else:
                    for u in cutlass.range_constexpr(SUB):
                        if cutlass.const_expr(u == 0 or self.opt & 1024):
                            self.store_fc2(tDrAcc, off, qoff, v, u)
                        else:
                            if valid > 8 * u:
                                self.store_fc2(tDrAcc, off, qoff, v, u)
            job = self.read_work(work_queue, queue_read.index, queue_read.phase)
            queue_read.advance()

    @cute.jit
    def push(self, sbuf, tbase, ibase, cbase, n_tile, blk, valid, tid):
        # staged: [tile][128 B] data then [tile][4 B] scales
        nch = valid * 8
        ioff = Int64(n_tile * self.tile) * self.k2 + Int64(blk * 128)
        coff = Int64(n_tile) * self.sfb_bytes + Int64(blk * 512)
        if cutlass.const_expr(self.xmode == 1):
            for r in cutlass.range_constexpr((self.tile * 8 + 127) // 128):
                c = tid + 128 * r
                if c < nch:
                    w = lds4(sbuf + c * 16)
                    if cutlass.const_expr(self.opt & 2):
                        stv4(ibase + ioff + Int64(c // 8) * self.k2 + Int64((c % 8) * 16), w[0], w[1], w[2], w[3])
                    else:
                        mc4(ibase + ioff + Int64(c // 8) * self.k2 + Int64((c % 8) * 16), w[0], w[1], w[2], w[3])
            if tid < valid:
                if cutlass.const_expr(self.opt & 2):
                    st32(cbase + coff + Int64(tid * 16), lds(sbuf + self.tile * 128 + tid * 4))
                else:
                    mc1(cbase + coff + Int64(tid * 16), lds(sbuf + self.tile * 128 + tid * 4))
        else:
            for r in cutlass.range_constexpr((self.tile * 8 + 127) // 128):
                c = tid + 128 * r
                if c < nch:
                    w = lds4(sbuf + c * 16)
                    o = ioff + Int64(c // 8) * self.k2 + Int64((c % 8) * 16)
                    for p in cutlass.range(self.npeer, unroll=1):
                        stv4(ld64(tbase + Int64(p * 8 + T_PEER * 8)) + o, w[0], w[1], w[2], w[3])
            if tid < valid:
                w0 = lds(sbuf + self.tile * 128 + tid * 4)
                for p in cutlass.range(self.npeer, unroll=1):
                    st32(ld64(tbase + Int64(p * 8 + (T_PEER + 32) * 8)) + coff + Int64(tid * 16), w0)

    @cute.jit
    def store_fc1(self, tDrAcc, ia, ca, sbuf, valid, u: cutlass.Constexpr[int]):
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx()) - self.first_epilogue_warp
        lane = cute.arch.lane_idx()
        o = 8 * u
        for i in cutlass.range_constexpr(8):
            pos = max_f32(tDrAcc[o + i], Float32(0.0))
            tDrAcc[o + i] = mul_rn(pos, pos)
        a = max_f32(tDrAcc[o], tDrAcc[o + 2])
        b = max_f32(tDrAcc[o + 1], tDrAcc[o + 3])
        for j in cutlass.range_constexpr(2, 4):
            a = max_f32(a, tDrAcc[o + 2 * j])
            b = max_f32(b, tDrAcc[o + 2 * j + 1])
        for shift in cutlass.range_constexpr(4, 1, -1):
            a = max_f32(a, cute.arch.shuffle_sync_bfly(a, 1 << shift))
            b = max_f32(b, cute.arch.shuffle_sync_bfly(b, 1 << shift))
        packed_scales = mega_ue8m0_scales(a, b)
        for t in cutlass.range_constexpr(2):
            token = (lane % 4) * 2 + t + o
            if token < valid:
                code = (packed_scales >> Uint32(8 * t)) & Uint32(255)
                inverse_bits = (Uint32(254) - code) << Uint32(23)
                lo = quantize_e4m3x2_rn(tDrAcc[o + t], tDrAcc[o + 2 + t], inverse_bits)
                hi = quantize_e4m3x2_rn(tDrAcc[o + 4 + t], tDrAcc[o + 6 + t], inverse_bits)
                word = Uint32(lo) | (Uint32(hi) << Uint32(16))
                if cutlass.const_expr(self.xmode != 0):
                    sts(sbuf + token * 128 + warp * 32 + (lane // 4) * 4, word)
                    if lane < 4:
                        sts8(sbuf + self.tile * 128 + token * 4 + warp, code)
                else:
                    st32(ia + Int64(token) * self.k2, word)
                    if lane < 4:
                        st8(ca + Int64(token * 16), code)

    @cute.jit
    def store_fc2x(self, tDrAcc, off, soff, v, u: cutlass.Constexpr[int]):
        o = 8 * u
        lane = cute.arch.lane_idx()
        for j in cutlass.range_constexpr(2):
            a0 = round_bf16(tDrAcc[o + j]); a1 = round_bf16(tDrAcc[o + j + 2])
            a2 = round_bf16(tDrAcc[o + j + 4]); a3 = round_bf16(tDrAcc[o + j + 6])
            q = fma_rn(a3, a3, fma_rn(a2, a2, fma_rn(a1, a1, fma_rn(a0, a0, Float32(0.0)))))
            b0 = cute.arch.shuffle_sync_bfly(a0, 4); b1 = cute.arch.shuffle_sync_bfly(a1, 4)
            b2 = cute.arch.shuffle_sync_bfly(a2, 4); b3 = cute.arch.shuffle_sync_bfly(a3, 4)
            q = fma_rn(b3, b3, fma_rn(b2, b2, fma_rn(b1, b1, fma_rn(b0, b0, q))))
            if (lane // 4) % 2 == 0:
                sts_f(soff + (o + j) * 4, q)
            if v > o + j:
                stv2(off + (o + j) * 2 * self.n2, pack_bf16x2_rn(a0, a1), pack_bf16x2_rn(a2, a3))

    @cute.jit
    def store_fc2s(self, tDrAcc, off, soff, v, u: cutlass.Constexpr[int]):
        o = 8 * u
        lane = cute.arch.lane_idx()
        for j in cutlass.range_constexpr(2):
            a0 = round_bf16(tDrAcc[o + j]); a1 = round_bf16(tDrAcc[o + j + 2])
            a2 = round_bf16(tDrAcc[o + j + 4]); a3 = round_bf16(tDrAcc[o + j + 6])
            q = fma_rn(a3, a3, fma_rn(a2, a2, fma_rn(a1, a1, mul_rn(a0, a0))))
            for shift in cutlass.range_constexpr(4, 1, -1):
                q = add_rn(q, cute.arch.shuffle_sync_bfly(q, 1 << shift))
            if lane < 4:
                sts_f(soff + (o + j) * 4, q)
            if v > o + j:
                stv2(off + (o + j) * 2 * self.n2, pack_bf16x2_rn(a0, a1), pack_bf16x2_rn(a2, a3))

    @cute.jit
    def store_fc2(self, tDrAcc, off, qoff, v, u: cutlass.Constexpr[int]):
        o = 8 * u
        lane = cute.arch.lane_idx()
        for j in cutlass.range_constexpr(2):
            if cutlass.const_expr(self.ssq):
                a0 = round_bf16(tDrAcc[o + j]); a1 = round_bf16(tDrAcc[o + j + 2])
                a2 = round_bf16(tDrAcc[o + j + 4]); a3 = round_bf16(tDrAcc[o + j + 6])
                q = fma_rn(a3, a3, fma_rn(a2, a2, fma_rn(a1, a1, mul_rn(a0, a0))))
                for shift in cutlass.range_constexpr(4, 1, -1):
                    q = add_rn(q, cute.arch.shuffle_sync_bfly(q, 1 << shift))
                if v > o + j:
                    stv2(off + (o + j) * 2 * self.n2, pack_bf16x2_rn(a0, a1), pack_bf16x2_rn(a2, a3))
                    if lane < 4:
                        stf(qoff + (o + j) * (self.n2 // 8), q)
            else:
                if v > o + j:
                    stv2(off + (o + j) * 2 * self.n2,
                         pack_bf16x2_rn(tDrAcc[o + j], tDrAcc[o + j + 2]),
                         pack_bf16x2_rn(tDrAcc[o + j + 4], tDrAcc[o + j + 6]))


@cache
def compiled(tile=8, ab=0, acc=4, i1=512, n2=1024, k2=4096, ne=256, phase=0, xmode=0, npeer=1, ssq=0, lag=2, order=0, opt=0, mix=0):
    global CLOB
    if not ab:
        ab = 6 if tile <= 8 else 5 if tile <= 32 else 4
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("compile before capture")
    num_tokens = cute.sym_int32()
    padded_rows = cute.sym_int32(divisibility=tile)

    def matrix(dtype, m, n, align=16):
        return make_fake_tensor(dtype, (m, n), (n, 1), assumed_align=align)

    rc = [make_fake_tensor(Int32, (cute.sym_int32(),), (1,), assumed_align=4) for _ in range(6)]
    k = PersistentRoutedMoE(tile, ab, acc, i1, n2, k2, ne, phase, xmode, npeer, ssq, lag, order, opt, mix)
    return cute.compile(
        k,
        matrix(Uint8, ne * i1, HIDDEN // 2, 32),
        matrix(Uint8, ne * i1, HIDDEN // 32),
        matrix(Uint8, ne * n2, k2 // 2, 32),
        matrix(Uint8, ne * n2, k2 // 32),
        matrix(Uint8, num_tokens, HIDDEN),
        matrix(Uint8, num_tokens, HIDDEN // 32),
        matrix(Uint8, padded_rows, k2),
        matrix(Uint8, cute.sym_int32(), k2 // 128 * 512),
        make_fake_tensor(Int64, (cute.sym_int32(),), (1,), assumed_align=16),
        *rc,
        Int32(1),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def max_tiles(num_tokens, tile, ne=256):
    routes = num_tokens * TOP_K
    filled = min(ne, routes)
    return filled + (routes - filled) // tile
