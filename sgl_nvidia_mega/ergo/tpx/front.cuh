// SPDX-License-Identifier: Apache-2.0
// Routing front of the TP-sharded Ergo experts: sigmoid top-8 (the arithmetic of ../gate_dispatch.cuh),
// MXFP8 input quantization (the arithmetic of mega_moe_pre_dispatch) and the tile metadata the
// persistent expert kernel reads, in one launch.
#pragma once

#include <tvm/ffi/container/tensor.h>

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/algorithm.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>
#include <sgl_kernel/quantization/fp8.cuh>

namespace sglang::ergo_tpx {

constexpr uint32_t kE = 256, kK = 8, kH = 8192, kTile = 8, kThreads = 256;
constexpr uint32_t kMaxRows = 256, kWords = kMaxRows / 32;
constexpr uint32_t kMaxTiles = kE + (kMaxRows * kK - kE) / kTile;  // 480
// int32 metadata layout
constexpr uint32_t kNumTiles = 0;
constexpr uint32_t kTileExpert = 4;
constexpr uint32_t kTileLimit = kTileExpert + 512;
constexpr uint32_t kCounters = kTileLimit + 512;
constexpr uint32_t kExp2Perm = kCounters + 512;
constexpr uint32_t kPerm2Tok = kExp2Perm + kMaxRows * kK;
constexpr uint32_t kMetaSize = kPerm2Tok + 512 * kTile + 4;
// 32-row tiles: at most 312 tiles, so the permuted rows extend past kMetaSize.
constexpr uint32_t kWideTile = 32, kWideRows = (kE + (kMaxRows * kK - kE) / kWideTile) * kWideTile;

struct FrontParams {
  const bf16_t* x;
  const float* scores;  // null: ids and weights are given
  const float* bias;
  const int32_t* num_non_padded;
  fp8_e4m3_t* q;
  uint8_t* sf;
  int32_t* ids;
  float* weights;
  int32_t* meta;
  const int64_t* slots;  // [rows*8] destination of each route
  int64_t* dest;         // [permuted rows]
  uint32_t* ticket;
  uint32_t rows;
  uint32_t route_ctas;
  float scale;
  uint32_t tile;
};

SGL_DEVICE void route_row(const FrontParams& p, uint32_t row) {
  using namespace device;
  const uint32_t lane = threadIdx.x % 32;
  if (p.num_non_padded && row >= static_cast<uint32_t>(*p.num_non_padded)) {
    if (lane < 8) {
      p.ids[row * 8 + lane] = -1;
      p.weights[row * 8 + lane] = 0.0f;
    }
    return;
  }
  uint32_t ranks[8], key[8];
  float vals[8];
  const float4* s4 = reinterpret_cast<const float4*>(p.scores + row * kE + lane * 8);
  const float4* b4 = reinterpret_cast<const float4*>(p.bias + lane * 8);
  const float4 sa = s4[0], sb = s4[1], ba = b4[0], bb = b4[1];
  const float sc[8] = {sa.x, sa.y, sa.z, sa.w, sb.x, sb.y, sb.z, sb.w};
  const float bi[8] = {ba.x, ba.y, ba.z, ba.w, bb.x, bb.y, bb.z, bb.w};
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    const float x = activation::sigmoid(sc[i]);
    const float rank = x + bi[i];
    const auto bits = __float_as_uint((rank == rank) ? rank + 0.0f : -1e30f);
    ranks[i] = key[i] = bits ^ (static_cast<uint32_t>(static_cast<int32_t>(bits) >> 31) | 0x80000000u);
    vals[i] = x;
  }
  merge_sort(key);
  uint32_t last = 0, last_lane = 32, run = 0;
  float weight = 0.0f;
  uint32_t index = 0;
#pragma unroll
  for (uint32_t k = 0; k < 8; ++k) {
    const auto best = warp::reduce_max(key[0]);
    const auto src = warp::reduce_min(key[0] == best ? lane : 32u);
    run = best == last && src == last_lane ? run + 1 : 0;
    // nth equal key of the owner lane
    uint32_t mask = 0;
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) mask |= (ranks[i] == best ? 1u : 0u) << i;
    for (uint32_t i = 0; i < run; ++i) mask &= mask - 1;
    const uint32_t which = (__ffs(mask) - 1) & 7;
    float v = vals[0];
#pragma unroll
    for (uint32_t i = 1; i < 8; ++i) v = which == i ? vals[i] : v;
    v = __shfl_sync(0xffffffffu, v, src);
    const uint32_t id = src * 8 + __shfl_sync(0xffffffffu, which, src);
    if (lane == k) {
      weight = v;
      index = id;
    }
    last = best;
    last_lane = src;
#pragma unroll
    for (uint32_t j = 0; j < 7; ++j) key[j] = lane == src ? key[j + 1] : key[j];
    key[7] = lane == src ? 0 : key[7];
  }
  float sum = warp::reduce_sum<1, 8>(weight);
  const float norm = sum > 0.0f ? sum : 1.0f;
  float w;
  asm("div.full.f32 %0, %1, %2;" : "=f"(w) : "f"(weight), "f"(norm));
  if (lane < 8) {
    p.ids[row * 8 + lane] = index;
    p.weights[row * 8 + lane] = __fmul_rn(w * p.scale, 1.0f);
  }
}

SGL_DEVICE void build_meta(const FrontParams& p) {
  __shared__ uint32_t mask[kWords][kE];
  __shared__ uint32_t first[kE];
  __shared__ uint32_t wsum[8];
  __shared__ int32_t ids[kMaxRows * kK];
  const uint32_t t = threadIdx.x, lane = t % 32, wid = t / 32;
  const uint32_t routes = p.rows * kK, words = (p.rows + 31) / 32;
  for (uint32_t w = 0; w < words; ++w) mask[w][t] = 0;
  for (uint32_t r = t; r < routes; r += kThreads) ids[r] = __ldcg(p.ids + r);
  __syncthreads();
  for (uint32_t r = t; r < routes; r += kThreads) {
    const int32_t e = ids[r];
    if (e >= 0) atomicOr(&mask[(r / kK) / 32][e], 1u << ((r / kK) % 32));
  }
  __syncthreads();
  uint32_t cnt = 0;
  for (uint32_t w = 0; w < words; ++w) cnt += __popc(mask[w][t]);
  const uint32_t tile = p.tile;
  const uint32_t tiles = (cnt + tile - 1) / tile;
  uint32_t inc = tiles;
#pragma unroll
  for (uint32_t o = 1; o < 32; o <<= 1) {
    const uint32_t v = __shfl_up_sync(0xffffffffu, inc, o);
    if (lane >= o) inc += v;
  }
  if (lane == 31) wsum[wid] = inc;
  __syncthreads();
  uint32_t before = 0, total = 0;
#pragma unroll
  for (uint32_t w = 0; w < 8; ++w) {
    const uint32_t v = wsum[w];
    before += w < wid ? v : 0;
    total += v;
  }
  const uint32_t t0 = before + inc - tiles;
  first[t] = t0 * tile;
  for (uint32_t j = 0; j < tiles; ++j) {
    p.meta[kTileExpert + t0 + j] = t;
    p.meta[kTileLimit + t0 + j] = min((t0 + j + 1) * tile, t0 * tile + cnt);
    p.meta[kCounters + t0 + j] = 0;
  }
  // The expert kernel never reads padded rows; skip the long fill for wide tiles.
  if (tile == kTile)
    for (uint32_t r = t0 * tile + cnt; r < (t0 + tiles) * tile; ++r) p.meta[kPerm2Tok + r] = -1;
  if (t == 0) {
    p.meta[kNumTiles] = total;
    if (total == 0) p.meta[kTileExpert] = 0;  // the expert kernel reads entry 0 even when empty
  }
  __syncthreads();
  for (uint32_t r = t; r < routes; r += kThreads) {
    const int32_t e = ids[r];
    int32_t perm = -1;
    if (e >= 0) {
      const uint32_t tok = r / kK, w = tok / 32;
      uint32_t n = __popc(mask[w][e] & ((1u << (tok % 32)) - 1));
      for (uint32_t i = 0; i < w; ++i) n += __popc(mask[i][e]);
      perm = first[e] + n;
      p.meta[kPerm2Tok + perm] = tok;
      p.dest[perm] = p.slots[r];
    }
    p.meta[kExp2Perm + r] = perm;
  }
}

template <bool PDL>
__global__ __launch_bounds__(kThreads) void tpx_front(const __grid_constant__ FrontParams p) {
  using namespace device;
  PDLWaitPrimary<PDL>();
  if (blockIdx.x < p.route_ctas) {
    __shared__ uint32_t last;
    if (p.scores) {
      const uint32_t row = blockIdx.x * (kThreads / 32) + threadIdx.x / 32;
      if (row < p.rows) route_row(p, row);
      if (p.route_ctas > 1) {
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
          last = atomicAdd(p.ticket, 1u) == p.route_ctas - 1;
          if (last) *p.ticket = 0;
        }
        __syncthreads();
        if (!last) {
          PDLTriggerSecondary<PDL>();
          return;
        }
        __threadfence();
      } else {
        __syncthreads();
      }
    }
    PDLTriggerSecondary<PDL>();
    build_meta(p);
  } else {
    PDLTriggerSecondary<PDL>();
    const uint32_t i = (blockIdx.x - p.route_ctas) * kThreads + threadIdx.x;
    AlignedVector<bf16x2_t, 4> input;
    AlignedVector<fp8x2_e4m3_t, 4> output;
    input.load(p.x, i);
    float v[8];
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const auto [x, y] = cast<fp32x2_t>(input[j]);
      v[2 * j] = x;
      v[2 * j + 1] = y;
      amax = fmaxf(amax, fmaxf(fabsf(x), fabsf(y)));
    }
    amax = fmaxf(warp::reduce_max<4>(amax), 1e-10f);
    const uint32_t exponent = fp8::cast_to_ue8m0(amax / math::FP8_E4M3_MAX);
    const float inv = __uint_as_float((254u - exponent) << 23);
#pragma unroll
    for (int j = 0; j < 4; ++j) output[j] = fp8::pack_fp8(v[2 * j] * inv, v[2 * j + 1] * inv);
    output.store(p.q, i);
    if ((i & 3u) == 0) p.sf[i / 4] = static_cast<uint8_t>(exponent);
  }
}

template <bool PDL>
struct Front {
  using View = tvm::ffi::TensorView;
  static void run(const View x, const tvm::ffi::Optional<View> scores, const View bias,
                  const tvm::ffi::Optional<View> num_non_padded, const View q, const View sf, const View ids,
                  const View weights, const View meta, const View slots, const View dest, const View ticket,
                  double scale) {
    launch(x, scores, bias, num_non_padded, q, sf, ids, weights, meta, slots, dest, ticket, scale, kTile);
  }
  static void run_wide(const View x, const tvm::ffi::Optional<View> scores, const View bias,
                  const tvm::ffi::Optional<View> num_non_padded, const View q, const View sf, const View ids,
                  const View weights, const View meta, const View slots, const View dest, const View ticket,
                  double scale) {
    launch(x, scores, bias, num_non_padded, q, sf, ids, weights, meta, slots, dest, ticket, scale, kWideTile);
  }
  static void launch(const View x, const tvm::ffi::Optional<View> scores, const View bias,
                  const tvm::ffi::Optional<View> num_non_padded, const View q, const View sf, const View ids,
                  const View weights, const View meta, const View slots, const View dest, const View ticket,
                  double scale, uint32_t tile) {
    using namespace host;
    auto dev = SymbolicDevice{};
    dev.set_options<kDLGPU>();
    auto m = SymbolicSize{"tokens"};
    TensorMatcher({m, 8192}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(16).verify(x);
    TensorMatcher({256}).with_dtype<float>().with_device(dev).verify(bias);
    const uint32_t rows = m.unwrap();
    RuntimeCheck(rows >= 1 && rows <= kMaxRows, "tpx front: rows out of range");
    RuntimeCheck(meta.numel() >= kMetaSize && ids.numel() >= rows * kK && dest.numel() >= kMaxTiles * kTile,
                 "tpx front: buffers too small");
    if (tile != kTile)
      RuntimeCheck(meta.numel() >= kPerm2Tok + kWideRows && dest.numel() >= kWideRows, "tpx front: buffers too small");
    FrontParams p{};
    p.tile = tile;
    p.x = static_cast<const bf16_t*>(x.data_ptr());
    if (scores.has_value()) {
      TensorMatcher({m, 256}).with_dtype<float>().with_device(dev).ensure_alignment(16).verify(scores.value());
      p.scores = static_cast<const float*>(scores.value().data_ptr());
    }
    p.bias = static_cast<const float*>(bias.data_ptr());
    if (num_non_padded.has_value()) p.num_non_padded = static_cast<const int32_t*>(num_non_padded.value().data_ptr());
    p.q = static_cast<fp8_e4m3_t*>(q.data_ptr());
    p.sf = static_cast<uint8_t*>(sf.data_ptr());
    p.ids = static_cast<int32_t*>(ids.data_ptr());
    p.weights = static_cast<float*>(weights.data_ptr());
    p.meta = static_cast<int32_t*>(meta.data_ptr());
    p.slots = static_cast<const int64_t*>(slots.data_ptr());
    p.dest = static_cast<int64_t*>(dest.data_ptr());
    p.ticket = static_cast<uint32_t*>(ticket.data_ptr());
    p.rows = rows;
    p.route_ctas = p.scores ? (rows + 7) / 8 : 1;
    p.scale = static_cast<float>(scale);
    LaunchKernel(p.route_ctas + rows * 4, kThreads, dev.unwrap()).enable_pdl(PDL)(tpx_front<PDL>, p);
  }
};

}  // namespace sglang::ergo_tpx
