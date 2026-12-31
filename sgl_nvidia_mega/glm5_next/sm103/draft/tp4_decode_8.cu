// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// Postprocess the one-row BF16 draft head directly into the EAGLE top-1 sink.
// A single stream per rank serializes the launches, including graph replay.
namespace {

using U32 = unsigned;
using U64 = unsigned long long;

constexpr int kWidth = 38720;
constexpr int kSplits = DRAFT_SPLITS;
constexpr int kTiles = DRAFT_TILES;
static_assert(kSplits == 4 || kSplits == 8 || kSplits == 16);
static_assert(!DRAFT_CLUSTER || kSplits <= 8);
constexpr int kThreads = 5120 / kSplits / kTiles;
static_assert(kThreads % 32 == 0 && kThreads <= 1024);
constexpr int kPeers = 4;
constexpr int kPackets = kSplits * kPeers;
constexpr U32 kMask = 0xffffffffu;

// One BF16 order code plus a reverse shard index, so ties go to the first
// token. Collapse signed zero. FP32 -1e30 (the decode NaN replacement)
// falls strictly between BF16 0xf14a and 0xf149. Reserve its own code.
__device__ __forceinline__ U32 pack(U32 raw, U32 col) {
  if (raw == 0x8000u) raw = 0;
  U32 key = raw ^ ((raw & 0x8000u) ? 0xffffu : 0x8000u);
  key += (key >= 0x0eb6u);
  if ((raw & 0x7fffu) > 0x7f80u) key = 0x0eb6u;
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
  for (U32 attempts = 1;; ++attempts) {
    U64 msg;
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(msg) : "l"(p) : "memory");
    if (U32(msg >> 32) == epoch) return U32(msg);
    if ((attempts & 1023u) == 0 && now_ns() - start > 30000000000ull) asm volatile("trap;");
  }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(kThreads)
glm_tp4_fast_top1(const uint4* logits, U32* tickets, U64* p0, U64* p1, U64* p2, U64* p3,
                   int rank, float* probability, long long* token, long long* position,
#if GLM53_C1_TP == 0
                   long long* draft_column
#if DRAFT_ROWS
                   , int draft_stride
#endif
                   ) {
#if DRAFT_ROWS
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
  probability += row;
  token += row;
  position += row;
  draft_column += row * draft_stride;
#endif
#else
                   long long* draft_column) {
#endif  // GLM53_C1_TP
  __shared__ U32 best[kThreads / 32];
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int vec = blockIdx.x * kThreads + tid;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  // Issue the ticket and all loads before the packed-key computation.
  // With all splits in one cluster each CTA owns an epoch word; the
  // cluster launch guarantees that the fixed reader can make progress.
  U32 ticket = 0;
  if (tid == 0) {
#if DRAFT_CLUSTER
    ticket = tickets[blockIdx.x]++;
#else
    ticket = atomicAdd(tickets, 1u);
#endif
  }
  uint4 data[kTiles];
#pragma unroll
  for (int j = 0; j < kTiles; ++j) {
    int v = vec + j * kThreads * kSplits;
    if (8 * v < kWidth) data[j] = logits[v];
  }
  U32 local = 0;
#pragma unroll
  for (int j = 0; j < kTiles; ++j) {
    int col = 8 * (vec + j * kThreads * kSplits);
    if (col < kWidth) {
      uint4 x = data[j];
      local = max(local, max(max(pair_key(x.x, col), pair_key(x.y, col + 2)),
                             max(pair_key(x.z, col + 4), pair_key(x.w, col + 6))));
    }
  }
  U32 win = __reduce_max_sync(kMask, local);
  if (lane == 0) best[tid / 32] = win;
  __syncthreads();
  if (tid >= 32) return;

  win = __reduce_max_sync(kMask, lane < kThreads / 32 ? best[lane] : 0u);
  ticket = __shfl_sync(kMask, ticket, 0);
#if DRAFT_CLUSTER
  const bool reader = blockIdx.x == 0;
  const U32 epoch = ticket + 1u;
#else
  const bool reader = ticket % kSplits == kSplits - 1;
  const U32 epoch = ticket / kSplits + 1u;
#endif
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
  U64 pos = 0;
  if (reader && lane == 0)
    asm volatile("ld.global.u64 %0, [%1];" : "=l"(pos) : "l"(position) : "memory");
  __syncwarp();
  if (!reader) return;

  const U64* base = rank < 2 ? (rank == 0 ? p0 : p1) : (rank == 2 ? p2 : p3);
  const U64 start = now_ns();
  U32 score = 0;
  U32 index = kMask;
#pragma unroll
  for (int i = 0; i < kPackets; i += 32) {
    int offset = i + lane;
    if (offset >= kPackets) continue;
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
    *probability = 1.0f;
    *token = id;
    *draft_column = id;
    *position = static_cast<long long>(pos + 1);
  }
}
