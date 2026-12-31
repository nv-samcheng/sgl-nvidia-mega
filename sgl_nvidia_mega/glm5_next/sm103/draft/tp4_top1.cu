// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// Postprocess the one-row BF16 draft head directly into the EAGLE top-1 sink
// (decode) or an argmax candidate with torch.argmax semantics (draft extend).
// A single stream per rank serializes the launches, including graph replay.
namespace {

using U32 = unsigned;
using U64 = unsigned long long;

constexpr int kWidth = 38720;
constexpr int kSplits = DRAFT_SPLITS;
static_assert(kSplits == 8 || kSplits == 16 || kSplits == 32);
constexpr int kThreads = 5120 / kSplits;
constexpr int kPeers = 4;
constexpr int kPackets = kSplits * kPeers;
constexpr U32 kMask = 0xffffffffu;

// One BF16 order code plus a reverse shard index, so ties go to the first
// token. Collapse signed zero. FP32 -1e30 (the decode NaN replacement)
// falls strictly between BF16 0xf14a and 0xf149. Reserve its own code.
__device__ __forceinline__ U32 pack(U32 raw, U32 col) {
  if (raw == 0x8000u) raw = 0;
  U32 key = raw ^ ((raw & 0x8000u) ? 0xffffu : 0x8000u);
#if DRAFT_EXTEND
  if ((raw & 0x7fffu) > 0x7f80u) key = 0xffffu;
#else
  key += (key >= 0x0eb6u);
  if ((raw & 0x7fffu) > 0x7f80u) key = 0x0eb6u;
#endif
  return (key << 16) | (0xffffu - col);
}

__device__ __forceinline__ U32 pair_key(U32 bits, U32 col) {
  return max(pack(bits & 0xffffu, col), pack(bits >> 16, col + 1));
}

__device__ __forceinline__ U64 now_ns() {
  U64 ticks;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ticks));
  return ticks;
}

// Tags and payloads share one naturally aligned 64-bit word. Each slot has
// one writer. No separate flag, payload ordering fence or sentinel reset.
__device__ __forceinline__ U32 receive(const U64* p, U32 epoch, U64 start) {
  for (;;) {
    U64 msg;
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(msg) : "l"(p) : "memory");
    if (U32(msg >> 32) == epoch) return U32(msg);
    if (now_ns() - start > 30000000000ull) asm volatile("trap;");
  }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(kThreads)
#if DRAFT_EXTEND
glm_tp4_draft_extend(const uint4* logits, U32* tickets, U64* p0, U64* p1, U64* p2, U64* p3,
                     int rank, float* partials) {
#else
glm_tp4_draft_top1(const uint4* logits, U32* tickets, U64* p0, U64* p1, U64* p2, U64* p3,
                   int rank, float* probability, long long* token, long long* position,
                   long long* draft_column) {
#endif
#if GLM53_C1_TP == 0
#if DRAFT_ROWS && DRAFT_EXTEND
  // Each row has an independent sequence of tickets. Mixed batch sizes
  // can omit a row for any number of replays without reusing a live slot.
  const int row = blockIdx.y;
  const int offset = row * (2 * kPackets);
  logits += row * (kWidth / 8);
  tickets += row;
  p0 += offset;
  p1 += offset;
  p2 += offset;
  p3 += offset;
  partials += row * 4;
#endif
#endif  // GLM53_C1_TP
  __shared__ U32 best[kThreads / 32];
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int vec = blockIdx.x * kThreads + tid;
  const int col = 8 * vec;
  U32 local = 0;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (col < kWidth) {
    uint4 x = logits[vec];
    local = max(max(pair_key(x.x, col), pair_key(x.y, col + 2)),
                max(pair_key(x.z, col + 4), pair_key(x.w, col + 6)));
  }
  U32 win = __reduce_max_sync(kMask, local);
  if (lane == 0) best[tid / 32] = win;
  __syncthreads();
  if (tid >= 32) return;

  win = __reduce_max_sync(kMask, lane < kThreads / 32 ? best[lane] : 0u);
  // Tickets are local to a GPU. The last warp to take one waits only for
  // senders that have already started. No grid-wide residency requirement.
  U32 ticket = 0;
  if (lane == 0) ticket = atomicAdd(tickets, 1u);
  ticket = __shfl_sync(kMask, ticket, 0);
  const U32 epoch = ticket / kSplits + 1u;
  // Completing epoch e+1 requires every rank to have sent e+1, hence
  // consumed e. A slot is first reused at e+2. Power-of-two splits divide
  // 2^32, so ticket wrap occurs exactly between epochs.
  const U32 slot = (epoch & 1u) * kPackets;
  if (lane < kPeers) {
    U64* dest = lane < 2 ? (lane == 0 ? p0 : p1) : (lane == 2 ? p2 : p3);
    dest += slot + rank * kSplits + blockIdx.x;
    U64 msg = (U64(epoch) << 32) | win;
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(dest), "l"(msg) : "memory");
  }
  __syncwarp();
  if (ticket % kSplits != kSplits - 1) return;

  const U64* base = rank < 2 ? (rank == 0 ? p0 : p1) : (rank == 2 ? p2 : p3);
  const U64 start = now_ns();
  U32 score = 0;
  U32 index = kMask;
#pragma unroll
  for (int i = 0; i < kPackets; i += 32) {
    int offset = i + lane;
    U32 packet = receive(base + slot + offset, epoch, start);
    U32 s = packet >> 16;
    U32 id = (offset / kSplits) * kWidth + (0xffffu - (packet & 0xffffu));
    if (s > score || (s == score && id < index)) {
      score = s;
      index = id;
    }
  }
  U32 maximum = __reduce_max_sync(kMask, score);
  U32 id = __reduce_min_sync(kMask, score == maximum ? index : kMask);
  if (lane == 0) {
#if DRAFT_EXTEND
    // Single candidate for draft_topk1_argmax_from_partials. A NaN uses
    // the dedicated first-NaN slot and always wins over the score slots.
    bool nan = maximum == 0xffffu;
    U32 bf = maximum ^ (maximum & 0x8000u ? 0x8000u : 0xffffu);
    partials[0] = nan ? 0.f : float(bf);
    partials[1] = 0.f;
    partials[2] = float(id);
    partials[3] = nan ? float(id) : -1.f;
#else
    *probability = 1.0f;
    *token = id;
    *draft_column = id;
    *position += 1;
#endif
  }
}
