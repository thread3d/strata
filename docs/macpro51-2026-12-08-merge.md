# Merging main (0.2.29) into macpro51 — 2026-12-08

At the start of this session the branch `macpro51` was **698 commits ahead of and 2445 commits behind**
`origin/main` (tip `3f72fa282`, product **0.2.29**, Control 0.1.77, engine **0.1.75.1**).  The previous
merge (`4c5b58da3`, tag `working4`) had left the branch at "behind 0" against the then-main `2af30ccaa`;
main had moved 2445 commits since.  This page records the second merge, its resolutions, the three build
fixes an x86_64 Big Sur Metal build needs, and what was verified.

Merge commit **`65ccf7efd`**, pushed as `f5fe4b7c4..65ccf7efd`; the branch is **behind 0 / ahead 2446**
of `origin/main` afterwards.

## Divergence

| | commits |
|---|---|
| behind `origin/main` (`3f72fa282`) | 2445 |
| ahead of it | 698 |
| merge base | `2af30ccaa` (a parent of `4c5b58da3`) |

The branch side carries the inkling2 / Hy4 Metal ports, the Qwen3.6 (qwen36) engine and its tests, the
resurrected `engine/src/dsv41` DeepSeek engine, and the macpro51 64-lane (`lane32`/`sg32`) work.  Main
side carries 0.2.29: the M5 Max MPP / i8 / SF4 / GGUF-RCO Metal kernels, the shared `prefill` rewrite,
the residency-set runtime, the Qwen4 exactness gate, and the product/Control release.

## Conflicts (7 files)

Automatic merge produced exactly seven conflicted files.  `merge.renameLimit` was raised to 100000
first: without it git skipped inexact rename detection ("too many files") and the conflict set could
have been wrong (it was the same set either way).

| file | resolution |
|---|---|
| `engine/include/strata/artifact/model_family.hpp` | keep main's Hy4Flash refusal **and** the branch's `STRATA_GPU_METAL` / SYCL `where` clause |
| `engine/metal/CMakeLists.txt` | keep the branch's `dsv41` block **and** main's `q4_tf_probe`; the generic test glob removes the branch's q36 tests **and** main's hy4 tests |
| `engine/metal/src/engine/arena_budget.h`, `window.cpp` | keep `ArenaTerms` (the branch's log line) and fold main's `kBigMac` rule into it: `use_ram = phys >= kBigMac \|\| from_avail`, RAM term not consulted otherwise |
| `engine/metal/src/mtl_rt.mm` | keep the branch's AMD `alloc()` (vm_allocate staging → Private blit) and add main's `track()` + autorelease pool; keep main's `encode_flat` / `run_graph_flat` and the branch's `run_graph(..., bool serial)`; the segmented wait takes the branch's `wait_cb` deadline with main's `seg_tm_.wait_ms` timing |
| `engine/src/inkling2/metal/ink_metal_codecs.metal` | keep both: the branch's 32-row tiled GEMM `ink_linear_any_mm`, main's SF4 `simd_shuffle` and GGUF-RCO kernels |
| `engine/src/inkling2/metal/ink_metal_common.h` | `kMaxSec4Chunks = 8` (the branch's SQ-20 fix) **and** main's `page16k` |
| `engine/src/inkling2/metal/ink_metal_runner.h` | main's struct/pipelines kept, with the branch's `mat_ok` gates and `lib_mpp < 0` guards re-applied to the MPP trunk/MoE thresholds; `use_dspark` takes main's `!want_df2` and the branch's matrix-free cut-off |

The branch's `mat_ok` work and main's `m5` MPP work are orthogonal: `use_mpp` is still only set when
`lib_mpp >= 0`, and this card creates no MPP library, so main's new i8/f16 MPP branches stay unreached
here while remaining intact for Apple silicon.

## Build fixes this box needs (not conflicts, found by building)

1. **Residency-set types are absent from the 12.1 SDK.**  Main's `Impl::track/untrack/commit_residency_if_dirty`,
   `Context::enable_residency_set` and the `~Context` teardown use `MTLResidencySet` /
   `MTLResidencySetDescriptor`, which do not exist before the macOS 15 SDK.  The branch already guards
   its DeepSeek residency paths with `STRATA_SDK_VERSION >= 150000`; the same guard now wraps main's
   five regions (`mtl_rt.mm`).  A build against an older SDK reports no residency support at all.
2. **`i8_cpu_avx512_quantize` / `i8_cpu_avx512_expert` are undefined on x86_64 Metal.**  `prefill.cpp`
   calls them under `#if defined(__x86_64__)`; the Metal build has never compiled
   `src/kernels/cpu/kq_avx512.cpp` (the CUDA/HIP and SYCL backends add it with the ISA flags) because
   main's Metal build is arm64, where the call is compiled out.  They are now stubbed in
   `engine/metal/src/engine/stubs_i8.cpp` like the other absent backends: the RDNA23 route is never
   taken on Metal (the prompt chunks are `window.cpp`) and a call stops the engine with the name.
3. **`strata --help` crashed in `vfprintf`.**  `usage()` in `generate.cpp` is one literal-only
   `fprintf(stderr, ...)` and contains a bare `3%`, which the compiler reads as a conversion and which
   pulls a garbage pointer.  Escaped to `3%%`.  **This is present at `origin/main` too**, not a merge
   artefact: `strata --help` on any 0.2.29 build reads past its arguments.

## Verification

Build, exactly as recorded in the workspace AGENTS.md (`-DCMAKE_OSX_DEPLOYMENT_TARGET=11.0` kept: main's
file defaults to 15.0, which makes the availability checks compile-time true and crashes the
residency/arena path on Big Sur):

```
cmake -S engine/metal -B build-merge -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_OSX_DEPLOYMENT_TARGET=11.0 -DMETAL_CPP_DIR=~/projects/metal-cpp/metal-cpp \
      -DSTRATA_GGML_DIR=~/strata/third_party/strata-ggml -DSTRATA_BUILD_TESTS=ON
ninja -C build-merge -j 24          # rc=0, 233 targets
```

`ctest --test-dir build-merge`: **23 passed, 2 skipped, 0 failed** of 25 (172 s).  The two skips are
`prompt_workspace_growth` and `runtime_hello` (the Big Sur device-address limit).  Main added
`nvfp4_decode_model_test`, `type_geometry_oracle` and `quant_parity`; all pass, `quant_parity` against
the pinned `~/strata/third_party/strata-ggml`.

Installed and run on macpro51 (`/usr/local/bin/strata`, `strata-q36-metal`, `strata_ds4`):

| check | result |
|---|---|
| `strata --version` | `strata 0.1.75.1-metal` (was `0.1.59-metal` before the merge) |
| `strata --families` | `qwen4exp` |
| `strata --help` | prints, rc=0 (crashed before the `3%%` fix) |
| `strata_ds4 --version` | refuses by design: no `gpuAddress` / residency set on this card |
| `strata-q36-metal --model Qwen3.6-35B-A3B-Q4_K_M.gguf --prompt … --n 24 --text` | **rc=0, 24 tokens, 0.890 s/step** (warm; 1.265 s/step on the cold first run, expert arena fill 54.9 s vs 0.3 s) |

The 24 generated tokens are **identical to the pre-merge record** in
`terminal/bench/macpro51/results-qwen36.json` (`s_per_step 0.987`, same list through the known
`25562` near-tie), in both the cold and the warm run.  So the merge changed no engine arithmetic on
this pack; the warm 0.890 s/step is in line with the pre-merge sweep's 0.931.

## Open items

- The warm timing above is one run, not a five-run mean; the full matrix has not been re-run since
  the merge (`run_matrix.py` resumes from its results file, so a sweep needs cleared results).
- The `3%` bug should be fixed upstream rather than only here.
- `strata --families` lists only `qwen4exp`: Qwen3.6 remains the separate `strata-q36-metal` binary and
  inkling2/hy4 remain their own engines/opt-ins, as before the merge.
