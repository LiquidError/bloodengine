#include "adapter.h"
#include <stddef.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

// The CLI owns one process per generation. Keep the module resident until exit
// because ggml registers backend callbacks and loads additional shared libraries.
int32_t be_llama_generate(const char *plugin, const char *model, uint32_t context,
                          const int32_t *ids, size_t count, int32_t *out, size_t cap) {
    if (!plugin || !model || !ids || !out || !count || !cap ||
        context > INT32_MAX || count > context || cap > context - count)
        return BE_LLAMA_INVALID;
#ifdef _WIN32
    if (!plugin[0] || plugin[1] != ':' || (plugin[2] != '\\' && plugin[2] != '/'))
        return BE_LLAMA_LOAD;
    WCHAR path[32768];
    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, plugin, -1, path, 32768))
        return BE_LLAMA_LOAD;
    // LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR needs native separators when resolving
    // sibling DLLs, even for an otherwise valid absolute path from a shell.
    for (WCHAR *p = path; *p; ++p) {
        if (*p == L'/') *p = L'\\';
    }
    HMODULE handle = LoadLibraryExW(path, NULL,
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!handle) return BE_LLAMA_LOAD;
    be_llama_fn run = (be_llama_fn)GetProcAddress(handle, "be_llama_cuda_generate_v1");
#else
    if (plugin[0] != '/') return BE_LLAMA_LOAD;
    void *handle = dlopen(plugin, RTLD_NOW | RTLD_LOCAL);
    if (!handle) return BE_LLAMA_LOAD;
    be_llama_fn run = (be_llama_fn)dlsym(handle, "be_llama_cuda_generate_v1");
#endif
    if (!run) return BE_LLAMA_SYMBOL;
    return run(plugin, model, context, ids, (uint32_t)count, out, (uint32_t)cap);
}
