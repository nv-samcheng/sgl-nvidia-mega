// Common device helpers (from g02's k1.cuh).
#pragma once
#include <cstdint>
#include <cuda_runtime.h>
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;
typedef unsigned char u8;
#define DEV __device__ __forceinline__

DEV uint4 ldv(const void* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
DEV u32 ldvol(const u32* p) { u32 v; asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
DEV u64 gtime() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#ifndef FK_SPIN
#define FK_SPIN 60000000000ull
#endif
struct Spin {
  u64 dl = 0;
  DEV void tick() { u64 t = gtime(); if (!dl) dl = t + FK_SPIN; else if (t > dl) __trap(); }
};
DEV u32 wscan(u32 v, int lane) {
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) { u32 y = __shfl_up_sync(~0u, v, o); if (lane >= o) v += y; }
  return v;
}
DEV u32 atom_ar(u32* p, u32 v) { u32 o; asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory"); return o; }
DEV void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
