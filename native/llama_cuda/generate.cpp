// Optional, synchronous single-request adapter. Build separately against b13880.
#include "../../pkg/llama_cuda/native/adapter.h"
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <climits>
#include <cstdio>
#include <filesystem>
#include <memory>

#ifdef _WIN32
#define BE_EXPORT __declspec(dllexport)
#else
#define BE_EXPORT __attribute__((visibility("default")))
#endif

namespace {
struct Runtime {
    Runtime() { llama_backend_init(); }
    ~Runtime() { llama_backend_free(); }
};

int32_t generate(BE_LLAMA_ARGS) {
    if (!plugin || !model_path || !ids || !count || !output || !capacity ||
        context > INT_MAX || count > context || capacity > context - count)
        return BE_LLAMA_INVALID;

    // Search beside the adapter. ggml also honors GGML_BACKEND_PATH.
    auto dir = std::filesystem::u8path(plugin).parent_path().u8string();
    ggml_backend_load_all_from_path(dir.c_str());
    if (!ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) {
        std::fprintf(stderr, "llama-cuda: missing ggml CPU support library\n");
        return BE_LLAMA_LOAD;
    }
    Runtime runtime;
    auto device = ggml_backend_dev_by_name("CUDA0");
    if (!device || ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_GPU)
        return BE_LLAMA_DEVICE;
    std::fprintf(stderr, "llama-cuda: %s (%s)\n", ggml_backend_dev_name(device),
                 ggml_backend_dev_description(device));

    ggml_backend_dev_t devices[] = {device, nullptr};
    auto params = llama_model_default_params();
    params.devices = devices;
    params.n_gpu_layers = INT_MAX;
    params.split_mode = LLAMA_SPLIT_MODE_NONE;
    params.main_gpu = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(model_path, params), llama_model_free);
    if (!model) return BE_LLAMA_MODEL;
    auto vocab = llama_model_get_vocab(model.get());
    if (!vocab) return BE_LLAMA_MODEL;
    for (uint32_t i = 0; i < count; ++i)
        if (ids[i] < 0 || ids[i] >= llama_vocab_n_tokens(vocab)) return BE_LLAMA_TOKEN;

    auto cp = llama_context_default_params();
    cp.n_ctx = context;
    // Limit temporary GPU buffers during prefill on display-attached cards.
    cp.n_batch = std::min(context, 256u);
    cp.n_ubatch = std::min(context, 128u);
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx) return BE_LLAMA_CONTEXT;
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(
        llama_sampler_init_greedy(), llama_sampler_free);
    if (!batch || !sampler) return BE_LLAMA_CONTEXT;

    llama_pos pos = 0;
    auto decode = [&](const int32_t *input, uint32_t n) {
        llama_batch_ext_clear(batch.get());
        for (uint32_t i = 0; i < n; ++i, ++pos) {
            auto idx = llama_batch_ext_add_token(batch.get(), 0, input[i]);
            if (idx < 0 || !llama_batch_ext_set_pos(batch.get(), idx, &pos) ||
                !llama_batch_ext_set_output_logits(batch.get(), idx, i + 1 == n)) return false;
        }
        return llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
    };
    for (uint32_t start = 0; start < count;) {
        auto n = std::min(cp.n_batch, count - start);
        if (!decode(ids + start, n)) return BE_LLAMA_DECODE;
        start += n;
    }
    uint32_t produced = 0;
    while (produced < capacity) {
        auto id = llama_sampler_sample(sampler.get(), ctx.get(), -1);
        if (id < 0 || id >= llama_vocab_n_tokens(vocab)) return BE_LLAMA_DECODE;
        if (llama_vocab_is_eog(vocab, id)) break;
        output[produced++] = id;
        if (produced < capacity && !decode(&id, 1)) return BE_LLAMA_DECODE;
    }
    return static_cast<int32_t>(produced);
}
} // namespace

extern "C" BE_EXPORT int32_t be_llama_cuda_generate_v1(BE_LLAMA_ARGS) noexcept {
    try {
        return generate(plugin, model_path, context, ids, count, output, capacity);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "llama-cuda: %s\n", e.what());
        return BE_LLAMA_DECODE;
    } catch (...) {
        return BE_LLAMA_DECODE;
    }
}
