// K/1 sparse W2 for TP8 Ergo experts: shared definitions.
// Each rank owns 512 FC1 channels and 1024 W2 output channels (full K=4096) of every expert.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;
typedef unsigned char u8;
#define DEV __device__ __forceinline__

namespace k1 {
constexpr int H = 8192, TP = 8, TOPK = 8, KC = 4096, NOUT = 1024, KS = 96;
constexpr int CAPS = 68, CAPK = CAPS * KS;  // K entries per slot before falling back
constexpr int MAXS = 512;                   // slots
constexpr int WIN = 14;

// Per-slot header. Pass starts in 32-steps. nst == 0 && p1 < 0: slot takes the exact fallback and
// its act region holds raw codes [8][KC] followed by scales [8][KC/32].
struct __align__(16) Hdr { int nst, p1, p2, p3; };
}

DEV uint4 ldv(const void* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
DEV void st4(void* p, uint4 v) {
  asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
DEV void stmc(void* p, uint4 v) {
#ifdef K1_EMU
  st4(p, v);
#else
  asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#endif
}
DEV u32 ldvol(const u32* p) { u32 v; asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
DEV u64 gtime() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
struct Spin {
  u64 dl = 0;
  DEV void tick() { u64 t = gtime(); if (!dl) dl = t + 60000000000ull; else if (t > dl) __trap(); }
};
DEV u32 wscan(u32 v, int lane) {
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) { u32 y = __shfl_up_sync(~0u, v, o); if (lane >= o) v += y; }
  return v;
}
DEV void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEV void pdl_go() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
