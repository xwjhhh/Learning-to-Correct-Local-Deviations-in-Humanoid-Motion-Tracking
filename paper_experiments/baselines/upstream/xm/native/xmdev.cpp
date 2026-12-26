// TRACK LEARNER generation 11: XLA's device description as a launch setting (a preloaded library, no change of jaxlib).
// XLA (jaxlib 0.7.2) binds the CUDA driver through stub trampolines that call dlsym on the handle of libcuda.so.1, and it
// builds its device description (the input of the fusion cost model) from cuDeviceGetAttribute: 36 memory clock kHz, 37
// memory bus bits (memory rate = 2 * clock * bits / 8), 38 L2 bytes, 13 clock kHz, 16 SM count. This library defines dlsym:
// the lookup of cuDeviceGetAttribute gets a wrapper that answers XM_CUATTR_<id>=<value> from the environment and the
// card's own value for every other attribute. Use: LD_PRELOAD=native/bin/libxmdev.so XM_CUATTR_ON=1 XM_CUATTR_36=...
// Rule: ONE persistent cache folder per description (JAX's cache key does not know the description, and a program that
// was compiled under one description and is loaded under another can return wrong numbers).
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
extern "C" {
typedef int (*attr_fn)(int*, int, int);
typedef void* (*dlsym_fn)(void*, const char*);
static attr_fn real_attr = nullptr;
static dlsym_fn real_dlsym = nullptr;
static void note(const char* fmt, int a, int b, int c, int d) {
  const char* lf = getenv("XM_CUATTR_LOGFILE");
  if (!lf) return;
  FILE* f = fopen(lf, "a");
  if (f) { fprintf(f, fmt, a, b, c, d); fclose(f); }
}
static void find_dlsym() {
  if (real_dlsym) return;
  const char* vers[] = {"GLIBC_2.34", "GLIBC_2.2.5", "GLIBC_2.17"};
  for (int i = 0; i < 3 && !real_dlsym; i++) real_dlsym = (dlsym_fn)dlvsym(RTLD_NEXT, "dlsym", vers[i]);
}
int xm_cuDeviceGetAttribute(int* pi, int attrib, int dev) {
  if (!real_attr) return 999;
  int rc = real_attr(pi, attrib, dev);
  char name[64];
  snprintf(name, sizeof name, "XM_CUATTR_%d", attrib);
  const char* v = getenv(name);
  int before = *pi;
  if (v && rc == 0) *pi = atoi(v);
  note("attr %d rc %d real %d given %d\n", attrib, rc, before, *pi);
  return rc;
}
void* dlsym(void* handle, const char* name) {
  find_dlsym();
  if (!real_dlsym) return nullptr;
  void* p = real_dlsym(handle, name);
  if (p && name && strcmp(name, "cuDeviceGetAttribute") == 0 && getenv("XM_CUATTR_ON")) {
    real_attr = (attr_fn)p;
    note("hook dlsym cuDeviceGetAttribute %d %d %d %d\n", 1, 0, 0, 0);
    return (void*)&xm_cuDeviceGetAttribute;
  }
  return p;
}
}
