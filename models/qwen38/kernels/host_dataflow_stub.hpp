// Host-only stand-in for the tt-metal dataflow API, used to syntax-check
// Qwen3.8 kernels without opening a device.
#pragma once
#include <cstdint>
#define tt_l1_ptr
template <typename T>
inline T get_common_arg_val(uint32_t) { return T{}; }
template <typename T>
inline T get_arg_val(uint32_t) { return T{}; }
