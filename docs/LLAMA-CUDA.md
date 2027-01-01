# Portable CUDA completions with llama.cpp

Use this optional backend for a standalone text GGUF on a CUDA GPU supported by your llama.cpp build. Blood owns argument validation, GGUF tokenizer loading, prompt encoding and text decoding. A C11 bridge loads the selected adapter, which calls the llama.cpp C API in process for model loading, prefill and greedy decoding. There is no child process, server or model download. Default builds need neither llama.cpp nor a CUDA SDK.

## Build on Windows x64

Use Blood **0.0.30**, CMake 3.24+, Visual Studio 2022 x64 Developer PowerShell with C++ tools and the Windows SDK. The adapter links to the [llama.cpp b13880](https://github.com/ggml-org/llama.cpp/releases/tag/b13880) shared libraries. Use matching headers, DLLs and CUDA runtime. The C API changes between releases. Do not mix builds.

1. Extract the b13880 source archive. Set `LLAMA_SOURCE` to the directory containing `include/llama.h` and `ggml/include`.
2. Extract `llama-b13880-bin-win-cuda-12.4-x64.zip` and `cudart-llama-bin-win-cuda-12.4-x64.zip` into one trusted directory. Set `LLAMA_BIN` to the directory with `llama.dll`, `ggml*.dll`, CPU backend variants, CUDA and cuBLAS libraries. Select a compatible driver.
3. From this checkout run the following, with `MODEL` set to a local GGUF. Use absolute environment paths.

~~~powershell
blood build bloodengine.cli.main -o ./bloodengine.exe
cmake -S native/llama_cuda -B build/llama -G "Visual Studio 17 2022" -A x64 "-DLLAMA_SOURCE=$env:LLAMA_SOURCE" "-DLLAMA_BIN=$env:LLAMA_BIN"
cmake --build build/llama --config Release
cmake --install build/llama --config Release --prefix "$env:LLAMA_BIN"
$lib = Join-Path $env:LLAMA_BIN 'bloodengine_llama_cuda.dll'
./bloodengine.exe tokenize --model $env:MODEL --prompt 'pub fn greet'
./bloodengine.exe run --backend llama-cuda --engine-lib $lib --model $env:MODEL --prompt 'pub fn greet' --gen 16 --max-context 8192
~~~

MSVC import libraries are generated from the exported symbols with dumpbin and lib.exe. Only load trusted code. The adapter path is explicit and absolute. ggml discovers backends beside it and also honors its own `GGML_BACKEND_PATH` override. Leave that override unset for this setup.

## Linux build path

Use the same b13880 source tree and a matching shared CUDA build with all libraries together in `LLAMA_BIN`. This path has not been hardware-tested here.

~~~sh
blood build bloodengine.cli.main -o ./bloodengine
cmake -S native/llama_cuda -B build/llama -DCMAKE_BUILD_TYPE=Release -DLLAMA_SOURCE="$LLAMA_SOURCE" -DLLAMA_BIN="$LLAMA_BIN"
cmake --build build/llama
cmake --install build/llama --prefix "$LLAMA_BIN"
LD_LIBRARY_PATH="$LLAMA_BIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./bloodengine run --backend llama-cuda --engine-lib "$LLAMA_BIN/libbloodengine_llama_cuda.so" --model "$MODEL" --prompt 'pub fn greet' --gen 16
~~~

## Contract and verification

- Explicit `run --backend llama-cuda --engine-lib PATH --model GGUF` only. Provide exactly one raw `--prompt TEXT` or comma-separated `--ids 1,2,3`. No implicit chat template. Generation defaults to 24 tokens, context to 8192. Prompt and requested generation must fit. `--gen` and `--max-context` accept positive integers (aliases `--max-tokens` and `--max-seq`).
- The separate synchronous ABI in [adapter.h](../pkg/llama_cuda/native/adapter.h) is for one completion per process. No changes to native ABI v2, automatic discovery or serving. No sampling controls, speculative decoding, persistent KV cache or multimodal input. `tokenize` prints input IDs without initializing CUDA. `run` prints generated IDs and decoded text when a tokenizer is available. End-of-generation tokens are excluded.
- Requires CUDA0. Requests all layers on that device. Check stderr for the GPU name and actual layer placement. Host allocations and CPU operations can still occur. Missing CUDA causes a nonzero exit. Unload the runtime by exiting the process.
- Qwen GGUF metadata `qwen2` and `qwen35` now select single-digit splits before byte mapping. Qwen3.5 groups combining marks with letters. Compare full token sequences on representative inputs. Blood's Unicode tables are approximate, so these checks do not imply universal equivalence.

~~~powershell
./scripts/check_qwen_tokenizer.ps1 -Engine ./bloodengine.exe -Tokenizer "$env:LLAMA_BIN/llama-tokenize.exe" -Model $env:MODEL
./scripts/check_llama_cuda.ps1 -Engine ./bloodengine.exe -Plugin $lib -Model $env:MODEL -LongPrompt
~~~

The second check uses a real CUDA model twice, compares raw-ID and text paths, tests invalid inputs and optionally exercises 1025-token prefill. Greedy continuations can differ between CPU and GPU near a logit tie. The Windows smoke run used an RTX 3080 10 GiB with Qwen2.5-Coder-0.5B-Instruct Q8_0 and Qwen3.5 4B and 9B Q4_K_M. No throughput guarantee.
