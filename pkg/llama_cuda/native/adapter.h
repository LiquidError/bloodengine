#pragma once
#include <stdint.h>

// Borrowed, synchronous buffers. Returns count (possibly zero on EOG) or a negative status.
#define BE_LLAMA_ARGS const char *plugin, const char *model_path, uint32_t context, \
    const int32_t *ids, uint32_t count, int32_t *output, uint32_t capacity
typedef int32_t (*be_llama_fn)(BE_LLAMA_ARGS);
enum {
    BE_LLAMA_INVALID = -1, BE_LLAMA_LOAD = -2, BE_LLAMA_SYMBOL = -3,
    BE_LLAMA_DEVICE = -4, BE_LLAMA_MODEL = -5, BE_LLAMA_TOKEN = -6,
    BE_LLAMA_CONTEXT = -7, BE_LLAMA_DECODE = -8
};
