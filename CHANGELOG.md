# Changelog for MIGraphX

Full documentation for MIGraphX is available at
[https://rocmdocs.amd.com/projects/AMDMIGraphX/en/latest/](https://rocmdocs.amd.com/projects/AMDMIGraphX/en/latest/).

## Develop

### Added

* Added ONNX parser support for the `FLOAT8E4M3FN` and `FLOAT8E5M2` tensor element types.
* Added MXFP4 scaled GEMMs (`quant_dot` with block scales) on gfx1250. Its scaled WMMA reads FP4 packed along K, so an FP4 operand packed along another axis, such as a weight stored `[K, N]`, is repacked along K, at compile time for constant weights.
* Added scaled GEMMs on gfx1250 with blocks of 16 values per scale (`v_wmma_scale16`) as well as 32.
* Added mixed FP8 and FP4 scaled GEMMs on gfx1250, and E4M3 block scales on FP4 operands, the NVFP4-style `DequantizeLinear` of a `FLOAT8E4M3FN` scale by a per-tensor scale. The E4M3 values go to the scaled GEMM unchanged and the per-tensor scale multiplies its output.
* Added the `fp8e8m0fnu_type` data type for OCP MX (E8M0) block scales. The ONNX parser reads `FLOAT8E8M0` tensors in `QuantizeLinear`, `DequantizeLinear` (including `output_dtype`), `Cast` and `CastLike` (with `round_mode` and `saturate`), `convert` converts to and from it on the CPU and the GPU, and E8M0 scales of both operands of a scaled MXFP4 GEMM are passed to rocMLIR as 1-byte scales instead of float.
* Added `instruction::sym_eval_bounds`, which gives the range of the values of an instruction even when they depend on values only known at run time, such as the count of a comparison mask. Added symbolic compute for `min` and `max` (#5667).
* Added a `read_only_binary_cache` backend option that names a binary cache, such as one shipped with an application, that is searched after the writable binary cache and never modified.

### Changed

* Changed symbolic evaluation to preserve values through full multidimensional slices and reversals of length-one axes.
* Changed ONNX `Range` parsing to give the output a bounded symbolic dimension when the range of a run-time limit (such as a count of selected elements) can be inferred, and to set `dynamic_range`'s `max_output` to that bound, instead of an unbounded length (#5667).
* Changed symbolic evaluation of `convert` to also cover `float` and `double` for whole-number values, and extended it to `float` and `double` results of the binary operators (`add`, `sub`, `mul`, `div`, `min`, `max`), so a size computed as `int(min(limit, float(n)))`, as tf2onnx exports a TensorFlow `minimum`, keeps a symbolic value (#5515).

### Changed

* Changed `gather` symbolic evaluation to give the repeated value of data holding one value for every element without needing the indices, so a slice by a count read with a run-time index (as in the TensorFlow object detection postprocessing) stays static (#5513).

### Resolved issues

* Fixed wrong GPU results from QDQ models where a quantize/dequantize pair feeds an operator that is not quantized, such as `LRN`, `ReduceMean`, or an `Add` followed by `Relu`: `simplify_qdq` removed the pair, so that operator computed on values that were neither rounded nor clamped to the quantized range. CaffeNet, AlexNet, GoogLeNet and Inception-v1 from the ONNX model zoo failed on the GPU. `simplify_qdq` now removes a pair only when a quantize with the same scale and zero point applies the same rounding and clamping again (AIMIGRAPHX-1395).
* Fixed GPU compilation failures when a `concat` takes the same `pointwise` input more than once: `fuse_concat` now reuses the cloned pointwise submodule instead of creating duplicate modules with the same name, and the GPU `fused_concat` JIT compiler emits each pointwise helper once and delimits generated parameter names to avoid index collisions (#5712).
* Fixed incorrect output (for example, rows that are all 0) from layer norm, group norm and instance norm in models compiled with `quantize_fp16` (`--fp16`). The variance `mean(x*x) - mean(x)^2` is now calculated in float for low precision types. In the eager compile mode, rows with values more than 256 in magnitude can still be 0 (#5714).
* Fixed a parse failure in `HardSigmoid` and `HardSwish` when an input has a dynamic shape (#5701).
* Fixed GPU run failures with "invalid configuration argument" when a device operation such as `contiguous` runs on an empty tensor (a dimension of size 0), as with a dynamic shape that is empty at run time: a kernel launch of no threads is now skipped.
* Fixed an ONNX `Loop` that only ends on its condition, as in the tf2onnx export of a while loop over the images of a batch (SSD-MobileNet): its trip count is the largest int64, so it became a loop operator with 65,535 iterations and a scan output of that many rows, which ran out of memory when compiling the model. The parser now unrolls such a loop, up to 16 iterations, when the condition can be evaluated while parsing, such as for a fixed batch size.
* Fixed GPU compile failures ("No valid tuned compilation for gather") for an operation with a dynamic input shape and a static output shape, such as the `gather` of the boxes after `NonMaxSuppression` in SSD-MobileNet: the kernel is now compiled at run time with the shape of its inputs, like an operation with a dynamic output (AIMIGRAPHX-1256). A `dynamic_code_object_op` also remembers its last 8 input shapes instead of only the last one.
* Fixed GPU run failures with "elements() called on dynamic shape" when the output buffer of a two-input `reshape` (an `allocate` with dims computed at run time, as when a `Reshape` is parsed for a symbolic shape) reached a kernel that is compiled at run time: the buffer kept its symbolic shape, so the kernel could not be compiled for it. The buffer is now planned at the maximum size of its shape and viewed with its dims at run time (`hip::view_dims`), and an `allocate` with only a buffer type is left unchanged.
* Fixed wrong results from a quantized `concat` that is requantized, the ONNX `QLinearConcat` pattern: `simplify_qdq` removed the quantize/dequantize pair on each branch, so the branches lost their rounding. It now folds the branch scales into the output scale, as it does for `add`, and keeps each branch's rounding (#5400)
* Fixed wrong GPU results from a quantized `add` with a multiply by 1 (or a divide by 1, or an add or subtract of 0) between a `dequantizelinear` and the `add`, as in the residual blocks of yolov3: `simplify_qdq` did not recognize the quantized `add`, so it removed the quantize/dequantize pair on each input and the inputs lost their rounding and int8 saturation. It now removes these unit operations first (AIMIGRAPHX-1390).
* Fixed a GPU performance regression on gfx9 (yolov10n fp16 36-66% slower on MI300X and MI350X) where depthwise convolutions in a channels-last model ran on rocMLIR, which is several times slower for them than in channels-first. The MIGraphX channelwise convolution kernel, which supports channels-last and until now was only used on gfx11 and gfx12, now also runs depthwise convolutions on gfx9 (ROCM-35296).
* Fixed wrong results on gfx950 from an MXFP4 GEMM whose scales are shared by 16 values instead of 32, such as a `DequantizeLinear` with `block_size` 16: `simplify_qdq` made a scaled `quant_dot` from it, and rocMLIR, which reads one scale per 32 values, dropped every other scale. `simplify_qdq` now makes a scaled `quant_dot` only when the scales repeat in blocks of a size the target supports (32 on gfx950), and otherwise keeps the dequantized GEMM.
* Fixed wrong results from an MXFP4 GEMM whose FP4 operand has E4M3 block scales: `simplify_qdq` passed them to the scaled GEMM as float, which rocMLIR rounds to E8M0. Where the target can't take E4M3 scales, or for FP8 data on gfx950, the dequantized GEMM is now kept.
* Fixed `contiguous` on `fp4x2` tensors, which threw "fp4x2_type cannot be visited" when evaluated on the CPU, such as a transposed FP4 constant folded at compile time.
* Fixed ONNX `QuantizeLinear` rejecting an input and a scale of different types from opset 23, where ONNX allows it (for example an fp16 input with a float scale), and failing on such inputs when quantizing to FP4.
* Fixed wrong results from quantized average pooling, such as `QLinearGlobalAveragePool` or a QDQ `GlobalAveragePool`, after a uint8 quantize: `simplify_qdq` removed the quantize/dequantize pair in front of the pooling, so the pooling averaged values that were neither rounded nor clamped to the quantized range. When the zero point is 0 that clamp acts as a ReLU, so SqueezeNet INT8 gave too-low results on the GPU. `simplify_qdq` now folds the output scale into the pooling input, as it does for `add`, and keeps the rounding and clamping (AIMIGRAPHX-884).
* Fixed the ONNX parser decoding `FLOAT8E4M3FNUZ` tensors stored in `int32_data` as numeric values instead of as 8-bit patterns.
* Fixed `fp8_ocp_to_fnuz` turning `fp8e4m3fn` negative zero into NaN on GPUs without OCP fp8 support.
* Fixed a GPU `Loop` with more than 10 body outputs aborting with `stoi` while reading the output index from the padded parameter name (`#output_:00010`) (#5536).
* Fixed `migraphx-driver run` and `perf` aborting with "Tuple cannot be visited" on a program with a tuple output parameter, such as a GPU `NonZero` (#5533).
* Fixed ref `convert` to bool narrowing the value like `int8` instead of testing for nonzero (so `0.5` became false and `256` became 127), which also affected casts to bool folded as constants on every target (#5530).
* Fixed parsing ONNX `Tile` of an input with symbolic dimensions, which failed with "lens() called on a dynamic shape" even with constant repeats (#5574).
* Fixed parsing ONNX `LayerNormalization` with a dynamic input and a 1-D scale or bias, which failed with "lens() called on a dynamic shape" (#5572).
* Fixed fp16 attention blocks that `fuse_attention` leaves unfused, such as a decode step with a kv cache built by `Concat`, giving `NaN`: q.k^T was written as fp16 before the scale and could overflow. When MLIR takes the `dot`, the convert to float that a promoted softmax starts with is now fused into it, so it writes the float result (#5583).
* Fixed ONNX `ConvTranspose` with a nonzero `output_padding` and a nonzero end pad writing zeros, or only the bias, to the `output_padding` positions instead of their computed values (#5638).
* Fixed a GPU compilation failure that aborted the driver with "No valid tuned compilation for fused_concat" when a `concat` of `pointwise` results is followed by a conversion to a narrower type, such as the fp8 quantization of a float concat (`--fp8` on tinyllama, gfx942). The concat kernel's LDS tile was typed as the converted output, so a float could not be assigned to it. The tile now has the type of the values it holds, and the 64 KB LDS limit check uses that element size.
* Fixed a GPU compilation failure that aborted the driver with "No valid tuned compilation for fused_concat" under `--fp8` (wlang_gru, wlang_lstm, yolov5s): a `fused_concat` was vectorized even when a fused `pointwise` module holds an fp8 value, such as a quantize followed by a dequantize, and the fp8 classes cannot form a vector type. `fused_concat` now follows `pointwise` in not vectorizing a module with an fp8 or e8m0 value.

### Optimized

* Improved convolution performance on large inputs by having the default `channels_auto` value of the `convolution_layout` backend option weigh each layout and contiguous copy by the bytes it moves instead of counting copies, so full-resolution activation copies no longer make it pick `channels_last` over a faster `channels_first`. This applies on gfx11 and gfx12; other GPUs keep counting copies (#5503).
* Changed GPU tuning to time candidates as HIP graphs when every candidate for a problem launches only kernels. This removes host launch gaps from the measurements of kernels that run for a few microseconds, so tuning picks faster solutions (#5485).
* Improved the speed of loading and saving compiled programs with `migraphx::load` and `migraphx::save`. Loading no longer deep-copies msgpack values, the module tree and operator fields, and saving no longer copies the map of instruction names for every instruction. GPU code objects are now saved in the MXR as one binary instead of an array with one value per byte. MXR files saved by earlier versions still load, and earlier versions can load the new files. On a program with 7,920 code objects, loading drops from 6.5 s to 1.6 s and saving from 83 s to 2.5 s (#5732).
* Improved the run time of programs that read tuple outputs many times, such as the `select_module` outputs of a program compiled with a symbolic batch dimension (`--enable-symbolic`). Copying a tuple argument now shares its elements instead of copying each one.

## MIGraphX 2.20 for ROCm 10.3.0

### Added

* The binary cache is compressed with zstd, which makes a directory cache about half and a SQLite cache about 40% of the uncompressed size. MIGraphX now requires zstd to build.
* Added MXR recompiling: `migraphx-driver compile --recompilable` stores each GPU kernel's compile recipe in the MXR, and `migraphx-driver recompile` (`program::recompile`) recompiles the kernels of a compiled MXR for another GPU, of a newer or an older generation, including cross-compiling with `--gpu-arch` and exhaustive tuning, without the original model. MXR files can be opened without loading their kernels (`file_options::finalize`). Setting `MIGRAPHX_GPU_DUMP_BENCHMARK_MXR` also dumps the unresolved benchmark candidates of a recompile as standalone MXRs for external tuning. A `--recompilable` compile fails, naming the instruction and the library, when an instruction would use an external library (MIOpen, rocBLAS, hipBLASLt, or CK), since it could not be recompiled for another GPU (#5466, #5581, #5618).
* Added support for the `gfx1250-strict` offload target. It is a distinct target from `gfx1250`, so it gets its own code objects and kernel caches, and uses the same feature selection as `gfx1250`. Hyphenated processor names are now handled when parsing the GPU generation, when stripping arch flags in CMake, and when verifying offload archs, which previously could not tell `gfx1250` from `gfx1250-strict` (#5601).
* Added the `mlir_float16_accumulation` GPU backend option, also settable through `MIGRAPHX_GPU_OPTIONS`, which sets the `rock.float16_accumulation` attribute on MLIR kernels so rocMLIR can use WMMA instructions with 16-bit accumulation for GEMMs and convolutions on gfx1250 (#5605).
* Added KV cache attention flash decoding, based on env var (#5439).
* Added the `lds_carveout`, `mlir_num_ctas` and `mlir_warp_specialize` GPU backend options for MLIR kernels, also settable through `MIGRAPHX_GPU_OPTIONS`. They are requests to rocMLIR, which builds the candidates: `lds_carveout` (-1 for the driver default, or 0 to 100) is the LDS share of a shared L1/LDS pool that a kernel is compiled against and launched with, `mlir_num_ctas` (0, 1, 2, 4, 8 or 16; default 1) requests a workgroup-cluster size, and `mlir_warp_specialize` (`off`, `tune` or `force`; default `off`) requests warp-specialized candidates. The `mlir_num_ctas` and `mlir_warp_specialize` requests need a rocMLIR library with version 3 of the Rock C API and are ignored with a warning by older ones (#5613).
* Added external weights for MXR files: `migraphx-driver --external-weights [N]` (`file_options::external_weights_threshold`, or `external_weights=N` in the Python `save`) saves each literal of at least N bytes (default `128K`; `K`, `M` and `G` suffixes accepted) to a separate weights file at 64-byte aligned offsets with an MD5 checksum, and loading maps the weights file read-only instead of reading it. Each save writes a new weights file `<stem>.<id><extension>` named after the base `<output>.data` (or `--external-weights-file`), publishes it before the MXR, and then deletes the weights files of the replaced MXR that are no longer referenced, so a loaded program never sees its weights change. Loading rejects external data files whose real location is outside the MXR's directory unless the directory is allowed with `--external-data-allow` (`file_options::external_data_allowed_paths`, `migraphx_file_options_add_external_data_allowed_path`, or `external_data_allowed_paths` in the Python `load`). `--reuse-external-data` saves references to the weights files the literals of a loaded MXR were read from. `migraphx-driver recompile` turns it on, together with `--external-weights`, for an MXR with external weights, so the recompiled MXR points at the weights file of the MXR it was recompiled from; setting `MIGRAPHX_RECOMPILE_INLINE_MXR` saves the weights as the given options say instead. `--verify-external-weights` checks the checksums on load as an integrity check against corruption (#5591).
* Added `onnx_options::map_input_values` and the driver option `--input-value` to give an ONNX input values instead of making it a parameter, so an `If` on that input only parses the branch it takes, for example the merged decoder of a model with KV cache (#5548).
* Added support for bounded data-dependent symbolic dimensions in `split_sym_dim`, including dynamic `NonZero`, `NonMaxSuppression`, `TopK`, `Concat`, `Reshape`, gather, and scatter graphs used by SSD and Mask R-CNN (#5450).
* Added ONNX support for symbolic GroupQueryAttention and RotaryEmbedding inputs, run-time `k` for Trilu, symbolic Expand targets, and run-time symbolic Slice bounds.
* Added OCP fp8 support for gfx1170, gfx1171, and gfx1172 (#5502).

### Changed

* Changed symbolic evaluation of `add`, `sub`, `mul` and `div` to also compute int32 values, and of `convert` to also convert from `bool`, so sizes that tf2onnx computes in int32, such as the pad size after `NonMaxSuppression`, keep a symbolic or static dimension (#5511).
* Changed `module::get_parameters` to return the parameters in their parameter order, the same order as `get_parameter_names`, and saved programs to store that order as part of the `@param` operator.
* Changed fp8 `dot` and `quant_dot` to always run through MLIR on GPUs with fp8 support, instead of being converted to float when hipBLASLt is unavailable or left to hipBLASLt for large GEMMs (#5502).

### Resolved issues

* Fixed the benchmark MXR files that `MIGRAPHX_GPU_DUMP_BENCHMARK_MXR` dumps for split-K MLIR GEMM candidates failing to run with "Not computable: gpu::precompile_op", so split-K candidates were never timed and never chosen. Compiling the zero fill that a split-K kernel needs left the replaced `gpu::precompile_op` behind in the saved program. It is now removed before the program is saved.
* Fixed MLIR kernels with a cluster size above one, which exhaustive tuning can pick, being launched without their cluster size, so they could compute wrong output. They are now launched with `hipDrvLaunchKernelEx` and their cluster size (#5613).
* Fixed `dynamic_loader` treating a successful `dlopen` as a failed load when a library constructor leaves a stale `dlerror` message pending. This made loading `libmigraphx_gpu` fail, and the ONNX Runtime MIGraphX EP fall back to the CPU, with the ROCm runtimes where rocprofiler-register's failed `rocprofiler_configure` lookup is no longer followed by a successful `dlsym`.
* Fixed `migraphx-driver verify` exiting with code 0 when verification fails, which made scripts and CI that check only the exit code record failed verifications as passing. `verify` now exits with a non-zero code whenever it reports a verification failure, in the default mode and with `--per-instruction`, `--reduce`, `--bisect`, and `--layerwise`. `--reduce` and `--bisect` only compare truncated programs, and `--bisect` does not compare the operation that produces the program output, so a mismatch there is not reported by `--bisect` (AIMIGRAPHX-1316).
* Fixed compiling an `if` whose branches return non-standard views, such as transposes, failing with "Invalid module": a pass that changed the outputs of the branches, such as `auto_contiguous` making them standard, left the `if` with the shapes of the old outputs. The pass manager now updates the shape of an instruction, such as an `if` or `loop`, whose submodules a pass changed (#5549).
* Fixed `simplify_reshapes` generating an inverse shape transform that merges a split axis's sub-axes in the wrong order when a transpose separates the split from the merge, producing a correctly shaped output with its data permuted (#5563).
* Fixed GPU kernel compilation aborting on HIP toolchains whose clang emits the experimental `-Wlifetime-safety-experimental-field-origin-escape` warning, which is treated as an error under the `-Weverything -Werror` flags used for JIT kernel compilation and is a false positive on `tensor_view`'s non-owning pointer accessors (ROCM-34291).
* Fixed parsing ONNX models where a node with a subgraph (for example `Loop`) is listed before the producer of a value its subgraph reads from the outer scope, which failed with "unavailable due to unordered nodes" (#5507).
* Fixed GPU `broadcast_with_dims` (ONNX `Expand` to a run-time shape) reading its dims on the host from GPU memory without a copy or a stream sync, which could give the output a wrong shape when a kernel computes the dims (#5531).
* Fixed the GPU target leaving a two-input `reshape` (reshape into an output buffer) in the program when the data cannot be viewed with the buffer's layout, which copied on the host with `std::copy` over GPU memory without a stream sync. It appeared in the symbolic (`--enable-symbolic`) LLM path between padded blocks, where it made Dolly-v2's attention read unfinished keys and queries and produce wrong, run-to-run different results on MI250. The data is now copied into the buffer by a device kernel (#5662).
* Fixed `compute_broadcasted_lens` broadcasting a dimension of 1 to 1 instead of 0 when the other dimension is 0, which made `broadcast_with_dims` produce one element for an empty target dimension (#5529).
* Fixed a GPU memory access fault when an ONNX `Flatten` has a symbolic input: the `flatten` operator is not rewritten to a `reshape` for a symbolic shape and copied its input into a host buffer, which the next GPU kernel then read. The ONNX parser now emits a `reshape` through a new `flatten` op builder (#5627).
* Fixed `eliminate_concat` returning a strided view of the concat buffer as a program output when a concat input is also returned (for example a time cache kept as the last frames of a `concat`), which made integrations that allocate packed outputs, such as the ONNX Runtime MIGraphX EP, write past the end of the output buffer (#5484).
* Fixed incorrect MaxPool results for negative inputs when `eliminate_pad` folds explicit zero padding (#5537).
* Fixed `simplify_algebra` creating a cycle, and the compile crashing or running out of memory, when `find_splits` fused a group whose members read each other, as in the TensorFlow object detection box decoder (#5517).
* Fixed `ScatterND` ignoring negative indices, which the ONNX specification allows: they now count back from the end of their dimension on the reference and GPU targets. Before, a negative index was used as a huge unsigned offset and wrote out of bounds, which crashed the process, gave silently wrong results, or faulted the GPU (ROCM-30410). An index that is still outside the dimension raises an error on the reference target; on the GPU target the indices are required to be in bounds, as ONNX specifies, and this is only asserted. The same holds for programs with symbolic (dynamic) dimensions on the GPU, where the pass that pads the data now normalizes negative indices against the unpadded sizes (#5527).
* Fixed the GPU `gathernd` kernel reading its indices through a raw pointer, which gave wrong results and could read out of bounds when the indices are not in a standard layout, such as the transposed `NonZero` output in the ONNX export of `x[mask]`.
* Fixed `simplify_reshapes` failing with "same_dims: Dimensions do not match" when a pointwise operation takes a `squeeze` of a one-element `slice` to a scalar (#5516).
* Fixed GPU programs compiled with `offload_copy` failing at run time with `Gpu register failed: invalid argument` when an input has no elements, such as a KV cache of length 0, and failing to copy back an empty output (#5559).
* Fixed GPU compile hanging in `simplify_algebra` when the branches of an `if` use the same value of the enclosing module, for example a `MatMul` of the same input in both branches: the horizontal dot fusion and `find_splits` now only take the users in the module being simplified (#5546).
* Fixed a GPU memory access fault when a single-element constant is converted to a wider type (for example an `int32` index or a `float` `Loop` trip count converted to `int64`): `propagate_constant` folds the `convert` again instead of leaving it to run on the host (regression from #5138).
* Fixed GPU `fixed_pad` of a non-standard int64 tensor, such as the box indices of a `NonMaxSuppression` result that `split_sym_dim` pads to their bound, failing with "Unsupported data type on GPU" (#5524).
* Fixed `simplify_reshapes` replacing a slice of a 1-D tensor broadcast to a higher rank with the bare slice, which failed compile with `Dimensions do not match` (#5558).
* Fixed `eliminate_convert` removing nested converts that change the values, a round trip through bool or a truncation from a floating point to an integer type (for example `float -> bool -> float` returned the input instead of 0 or 1) (#5534).
* Fixed GPU MLIR fusion of a dot or convolution in a branch of an `if` that reads values of the enclosing module, which failed with `gpu::mlir_op: Mismatched dims` because those inputs were dropped (#5547).
* Fixed saved programs losing the order of their parameters: after `migraphx::load`, `get_parameter_names` returned them reversed or permuted, and a `loop` body, which takes its inputs in that order, read the iteration number as the condition and its other inputs from the wrong arguments.
* Fixed a GPU `Loop` scan output staying all zeros when the loop body returns one of its parameters, a constant or a value of the outer graph as that scan output, for example a `Range` exported as a `Loop` (#5496).
* Fixed parsing ONNX models whose sibling subgraphs (for example the bodies of two `Loop` nodes) use the same parameter names, which failed with "subgraph ... has parameter name ... existing in parent graph" (#5103).
* Fixed parsing ONNX `Tile` with symbolic shapes when its repeats are computed from the `Shape` of a dynamic input and every repeat has a fixed value (#5575).
* Fixed parsing ONNX `GatherElements` with indices that have a dynamic shape, which failed with "lens() called on a dynamic shape" (#5576).
* Fixed out-of-process hiprtc compiles hanging on Windows: the `migraphx-hiprtc-driver` child could stay alive after writing its reply, because DLL detach deadlocked on compiler-library locks, so the parent never returned. The child now exits without running DLL detach.

### Optimized

* Optimized GPU kernels that use `uninitialized_buffer` for LDS by aligning it to at least 16 bytes by default, as clang does for plain arrays, so wide elements move with one LDS access; this recovers the ~20% FP32 `topk` slowdown introduced in #5324 (#5608).

## MIGraphX 2.19 for ROCm 10.2.0

### Added

* Added a binary cache for compiled GPU kernels: identical kernels within a model compile once, and setting the `MIGRAPHX_BINARY_CACHE` environment variable (or the `binary_cache` backend option) also persists them on disk so later compiles of the same kernels skip compilation entirely, in a directory or, for a path ending in `.db` or `.sqlite`, in a single SQLite database; a `binary_cache_verify` backend option recompiles reused kernels and fails if they differ.
* Optimized GridSample by adding a GPU JIT kernel for the ONNX `nearest`, `linear`/`bilinear`, and `cubic`/`bicubic` modes, replacing the `concat`+`gathernd` decomposition in the ONNX parser for those modes (#5139).
* Added the `split_sym_dim` pass, which specializes bounded symbolic dimensions into static `select_module` submodules (#5123).
* Added a `select_module_index` operator that runs one submodule chosen by a host integer. On GPU the index is a shared `hip::load_scalar`, and the select stays outside HIP graph capture (#5364).
* Added support for elementwise operations whose corresponding non-literal symbolic dimensions use different expressions, while requiring literal dimensions to match exactly (#5388).

### Changed

* Changed the ONNX `NonMaxSuppression` parser to trim its zero-padded indices output down to the number of selected boxes with a `dyn_slice`, so a parsed model now returns the ONNX specification's `[num_selected_indices, 3]` output instead of a fixed padded size. This removes the `MIGRAPHX_USE_DYNAMIC_NMS` environment variable that previously gated the trim (#5150).
* Changed `fixed_pad` to accept a configurable padding value (#5123).
* Changed lowered `select_module` instructions to use one caller-provided output buffer per result (#5123).
* Updated `eliminate_convert` to remove no-op and redundant nested `convert` instructions for dynamic and symbolic shapes (#5385).
* Updated `nonmaxsuppression` kernel to use uint32_t bitmask instead of bool type to get around number of elements > uint32_t (#5302).
* Enabled MLIR attention fusion by default on every GPU, not just gfx94x/gfx95x, gated per attention block on profitability: blocks whose head dim exceeds `attn_max_head_dim` (512 on wave64 devices, 256 on wave32) at kv lengths past `attn_wide_head_kv_len` (1024 on wave64, none on wave32), or with fewer than `attn_min_q_rows` total query rows (24 per CU), run as separate gemm and softmax kernels instead. The thresholds are configurable through the matching backend options, requesting `attention` in `MIGRAPHX_MLIR_USE_SPECIFIC_OPS` or the `mlir_use_specific_ops` backend option fuses every block regardless of the gate, and `!attention` in the backend option now disables the fusion on every device (#5405).

### Resolved issues

* Fixed the GPU `rewrite_reduce` pass's `mean(x^2) - mean(x)^2` rewrite of `LayerNormalization`-style variance reductions producing `NaN` outputs from catastrophic cancellation at large input magnitude, by clamping the computed variance to zero before it reaches `rsqrt` (AIMIGRAPHX-1376).
* Fixed `lower_reshape` returning a strided view as a program output when a reshape of a non-standard input (for example the last row sliced out of a KV-cache `concat`) reaches `@return`, which made `run` reject standard caller-provided output buffers (#5237).
* Fixed `migraphx.argument` created from a Python buffer (for example a NumPy array) not keeping that buffer alive, which left a dangling pointer when the buffer was a temporary (ROCm/TheRock#8939).
* Fixed `simplify_reshapes` generating invalid inverse shape transforms when moving an element-expanding shape-transform chain through a shared reduction (#5360).
* Fixed non-standard GPU output layouts being exposed to integrations that require packed tensors (#5345).
* Fixed mixed `uint8` and `int8` quantization (#5075).
* Fixed flash-decoding rebuild for fused `@literal`/`@outline` and extra score-shaped `@param` inputs (#5114).

### Optimized

* Optimized `dot` with repeated broadcasted input rows to evaluate one row and broadcast the result, avoiding large duplicate literals during constant propagation.
* Added a `simplify_algebra` rewrite that folds `dot(a, b) + dot(a, c)` into `dot(a, b + c)` when `b` and `c` are constant, so one GEMM with half the weights replaces two GEMMs (or a double-width horizontally fused GEMM plus slices and an add) (#5415).
* Reduced compile-time heap allocations in `simplify_algebra`, `simplify_reshapes`, and `fuse_pointwise`: `match::name` shares its name set across matcher copies, and read-only uses of an instruction's inputs bind a reference or move instead of copying the vector (#5362).

### Removed

* Removed the GPU layernorm fusion, including the `gpu::prelayernorm` and `gpu::preadd_layernorm` operators, their JIT compiler and kernel, the `find_layernorm_pointwise` fusion, and the `MIGRAPHX_ENABLE_LAYERNORM_FUSION` environment variable. Layernorms now compile through the generic pointwise and reduce fusions (#3465).

## MIGraphX 2.18 for ROCm 10.1.0

### Added

* Added a layered problem-cache priority list (searched in order, first hit wins), delivered to the GPU target through the `problem_cache_files` backend option (#5117).
* Added a `promote_storage_type` pass that treats the given types as storage-only, computing elementwise and reduction instructions of those types in float instead, and enabled it on the GPU target for `bf16` on architectures without native bf16 arithmetic instructions (#5138).
* Added a `dyn_slice` operator, `dyn_slice(data, starts, ends)`, whose symbolic `starts`/`ends` attributes describe the run-time bound inputs so a data-dependent slice keeps a symbolic output shape; the axes are an attribute since they must be known when the shape is computed (#5112).
* Added symbolic normalization of operator attributes holding `sym::expr`, clamping each value against its axis length symbolically (#5148).
* Added symbolic evaluation of tensor values to preserve ONNX shape-tensor expressions through arithmetic and dynamic shape consumers, including `Reshape`, `Range`, `Slice`, `Expand`, `ConstantOfShape`, and `Trilu` (#5148).
* Added find_concat_same_broadcast matcher to convert concat of identical broadcasts into a single multibroadcast to reduce hipCopy() (#5179).
* Added a `find_slice_reshaped_concat` matcher to `simplify_reshapes` that forwards a slice reading exactly one segment of a concat through intervening reshape/transpose view ops, removing the concat entirely (#5183).
* Added a `--layerwise` mode to `verify` that compares the reference and target layer by layer without recompiling (#5067).
* Added symbolic shapes to the Python API: dimensions as self-contained expression strings with optional `dyn_strides`, plus `shape.dyn_strides()`, `shape.symbolic()` and `dynamic_dimension.expression` (#5205).
* Added `migraphx::shape::make_symbolic_shape` and `migraphx_shape_create_symbolic` for building symbolic shapes from self-contained dimension and stride expressions, with a matching `migraphx::shape` constructor in `migraphx.hpp` (#5205).
* Added positional constraint and optimal lists to the symbolic variable text format, plus an overload of `migraphx::sym::var` taking a list of intervals (#5205).
* Added support for running verify through the API (#5334).

### Changed

* Replaced the rocMLIR backend compiler with rocmlirTriton to improve inference and compile time performance (#5215).
* `migraphx::sym::var` now requires valid identifier names. The ONNX parser sanitizes external names and disambiguates collisions; for example, unnamed axis 0 of input `0` becomes `_0_d0`, while a `dim_param` of `batch.size` becomes `batch_size` (#5205).
* Changed `propagate_constant` to skip folding a `convert` to a wider type, since that would enlarge the literal and lose the smaller storage type (#5138).
* The 1 arg `slice` operator accepts symbolic input shapes when every sliced axis has a fixed length. Slicing a non-fixed symbolic axis, or supplying the bounds as inputs, needs `dyn_slice` since the integer bounds cannot express a symbolic output extent (#5112).
* Rejected symbolic input shapes in the multi-input `slice` calls, and pointed both symbolic `slice` errors at `dyn_slice` (#5112).
* Updated `find_concat_reshape` matcher to fuse concats of reshapes whose inputs differ along the concat axis, as long as the non-axis dimensions match (#5181).
* Parsed ONNX `TopK` with a run-time `k` into `dyn_slice`, so the output shape carries `k` as a symbol instead of the widest possible dimension. A range-based dynamic input shape is now rejected; parse with symbolic shapes instead (#5150).
* Made the ONNX parser's per-node identifier unique across modules by prefixing it with the module name, which also renames parsed subgraph modules (for example `If_5_if` is now `main_If_5_if`) (#5150).
* The 1 arg `slice` operator accepts symbolic input shapes when every sliced axis has a fixed length. Slicing a non-fixed symbolic axis, or supplying the bounds as inputs, needs `dyn_slice` since the integer bounds cannot express a symbolic output extent (#5112).
* Changed the `nonzero` operator to return a tuple of its zero-padded indices and a new `num_nonzero` count, matching how `nonmaxsuppression` reports `num_selected`; the ONNX `NonZero` parser trims the padding with a `dyn_slice` so a parsed model returns the specification's `[rank, num_nonzero]` output (#5245).
* Changed `nonzero` to accept dynamic input shapes, padding the indices for the largest input the shape allows; on the GPU a dynamic input runs on the host because the kernel bakes the input lengths into its code object (#5245).
* Flash decoding is skipped when the KV sequence length is not divisible by the split count; uneven-split padding was removed (#5114).

### Resolved issues

* Fixed `find_conv_concat_split_fuse` skipping valid horizontal convolution fusion when the convolutions have different output-channel counts, which regressed Topaz trf/trfn performance on gfx1151 after #5167.
* Fixed a regression in `simplify_algebra` where `find_add_convs` and `find_conv_concat_split_fuse` could fuse parallel convolutions with mismatched spatial dimensions after `rewrite_convolution`, causing `CONCAT: all input dimensions should match` failures when compiling U-Net-style models (#5167).
* Fixed a GPU compile failure with `redefinition of parameter` when a pointwise fused into a reduce consumed the same tensor at more than one operand slot, which could happen with `--fp16` on models that slice a shared tensor into multiple branches (#5130).
* Fixed a parse failure in `Softplus` and `Softsign` when an input has a dynamic shape (#5136).
* Fixed the ONNX and TensorFlow DLLs leaking protobuf state when unloaded with `FreeLibrary` on Windows (#5157).
* Fixed the reference `convolution_backwards` operator to use type-appropriate accumulator storage: double for floating-point tensors and `int64_t` or `uint64_t` for integral tensors (#5248).
* Fixed host conversion of a float32 NaN to `migraphx::half` or `migraphx::bf16` producing an infinity when the NaN payload did not survive the narrowing, such as `0x7f800001` (#5193).
* Fixed `MatMulNBits` rejecting 2D (spec-layout) packed zero points by validating the zero point by element count instead of exact shape (#5266).
* Fixed `fuse_horizontal` creating cyclic graphs when a fusion group contained dependent operations (#5250).
* Fixed a GPU accuracy regression in unrolled GRU/LSTM graphs by partitioning `fuse_horizontal` key groups into independent subgroups, so dependent operations never fuse together while each independent subgroup still fuses (#5280).
* Fixed the `has_value` matcher matching a neighbouring representable value in narrow types, where its `float`-sized tolerance window spans several `fp8`/`bf16` values; the window is now scaled per literal type (#5190).
* Fixed accuracy issues resulting from LRN inputs being non-standard shapes (#5277).
* Fixed a GPU compile failure with `type 'float' cannot be used prior to '::'` when a pointwise fused into a reduce module had only broadcast reduce results as inputs. `prepare_reduce` now moves the broadcasts after such a pointwise so the reduce code generator sees a per-output scalar instead of a tensor.

### Optimized

* Fuse expert Silu Heads (MoE) into batched GEMM via fuse_horizontal (#5087).
* Extended `find_concat_op` to treat `unsqueeze` as a fusable `concat` input so the concat can be folded through it (#5180).
* Added `find_layout_broadcast` to `simplify_reshapes`, rewriting `layout(broadcast(x))` to `broadcast(layout(x))` so only the unique data is materialized instead of one full copy per broadcast output (#5141).
* Disabled nested MLIR context threading during GPU tuning to reduce compile-time allocation and contention (#5322).


## MIGraphX 2.17 for ROCm 10.0.0

### Added

* Added a verbose terminate handler for exceptions on Windows (#5084).
* Added a `--start-from` or `-s` flag to test binaries which resumes from a test name in the list instead of the beginning (#5072).
* Added a `lower_device_ops` pass that lowers `hip::fill`, `hip::copy`, and `gpu::contiguous` operators to code objects before `compile_ops` (#5030).

### Changed

* Allow for 1 arg slicing over a dynamic dimension (#5015).
* Route convolutions and dot operations through rocMLIR when MIOpen or GEMM libraries are disabled at build time (#5059).
* Updated `find_concat_same_input` to also rewrite `concat(x, ..., x)` when the concat axis is longer than 1, tiling the axis with `unsqueeze` + `multibroadcast` + `reshape` (#5142).
* Updated `find_concat_reshape` matcher to fuse concats of reshapes whose inputs differ along the concat axis, as long as the non-axis dimensions match (#5181).

### Resolved issues

* Fixed the reference `nonzero` operator to handle non-standard input layouts such as transposed or broadcasted tensors (#5046).
* Fixed validation to report a clear error when splitting `gpu::mlir_op` produces a pointwise module containing unsupported non-pointwise instructions (#5144).

### Optimized

* Optimized flash decoding recombination in `fuse_attention` to use the exp-normalize form (#5090).
* Added tuning for maximum block size to JIT reductions. On some configs there is 2x-10x perf improvement (#5056).

## MIGraphX 2.16 for ROCm 7.14.0

### Added

* Added `ArrayFeatureExtractor` ONNX operator support (#4742).
* Added support for building against ROCm 7.13 and newer using TheRock (#4952).
* Added YOLO26 object detection example notebook (#4639).
* Added `auto_pad` attribute support for the ONNX `ConvTranspose` operator, supporting `SAME_UPPER`, `SAME_LOWER`, and `VALID` padding modes for static shapes (#4638).
* Added a dedicated logger for MIGraphX (#4469).
* [Linux] Use HSA API to query number of chiplets for architectures where this is applicable (ex. gfx90a) (#4496).
* Added Eigen third party headers for ref GEMMs (#4631).
* Added a fuse_horizontal pass which batches independent cross embedding gather instructions (#4599).
* Added GPU JIT `Resize` kernel (#4553).
* Added environment variable `MIGRAPHX_SKIP_BENCHMARKING` which when enabled, skips tuning of MIGraphX and rocMLIR kernels (#4628).
* Added cross-compilation support for the GPU target, enabling compilation for a target architecture without a physical device present, with new API and `migraphx-driver` flag support, including a JSON object to specify device properties in the driver (#4795, #4981).
* Added Cubic resize jit kernel (#4652).
* Added JIT compiler for `fill` operation (#4666).
* Added trace callback function to allow inspection of instruction output buffers; see `examples/migraphx/cpp_trace_callback` for an example (#4780).
* Added JIT compiler for `multinomial` operation (#4721).
* Added build support for python 3.14 (#4754).
* Added debug symbols for MIGraphX instructions such that parsed and compiled instructions can be tracked back to their ONNX origin node (#4626).
* Added environment variable `MIGRAPHX_GPU_DUMP_BENCHMARK_MXR` to dump mxr files for benchmarking (#4766).
* Added FusedMatMul microsoft contrib operator (#4806).
* Added per-channel scale/zero-point support for `QLinearConv` operator (#4521).
* Added N-D scale and zero-point support for `QLinearMatMul` operator (#4521).
* Added test cases for `QLinearConv` per-channel scale and `QLinearMatMul` N-D per-channel quantization (#4521).
* Added horizontal fusion of gather ops that read the same constant embedding table into a single batched gather (#4727).
* Added find_concat_same_input matcher to convert concat(N*x) into multibroadcast(x) to reduce hipCopy() (#4891).
* Added driver warnings when inputs dimensions and/or values are not set (#4850).
* Added documentation for using debug symbols (#4945).
* Added gather_slice_concat_matcher for slice/concats on data axis of gather ops (#4725).
* Added `--log-stdout` flag to migraphx-driver to log to stdout instead of stderr (#4959).
* Added logging of debug symbols on exception thrown (#4978).
* Added slice squeeze matcher to propagate squeeze downstream and allow for parallel branches to merge together (#5004).
* Added GPU kernel for ONNX `NonMaxSuppression` operation and redesigned the `nonmaxsuppression` operation to better represent the data-dependent output shape in the MIGraphX IR (#4893).
* Added mixed length gather fusion in same_table_gather_horizontal_fusion to bundle gather kernels that share the same data (#5044).


### Changed

* Converted `nonzero` operator from device implementation to JIT compilation (#4720).
* Converted `prefix_scan_sum` operator from device implementation to JIT compilation (#4720).
* Converted `reverse` operator from device implementation to JIT compilation (#4645).
* Refactored instruction output alias to return a vector of aliases (#4540).
* Changed parsing of ONNX ops like ConstantOfShape to insert undefined if expected shape has 0 elements (#4567).
* Updated the ONNX clip operator to support opset 13 (#4518).
* Updated `argmin` and `argmax` ops to be implemented as reduction ops, so they now have JIT support and can fuse (#4620).
* Replaced usages of `std::cout` and `std::cerr` with the logger (#4732).
* Converted RNN variable sequence length operations (`rnn_var_sl_shift_sequence`, `rnn_var_sl_shift_output`, `rnn_var_sl_last_output`) from device implementation to JIT compilation (#4755).
* Allowing all grouped convolutions to go through rocMLIR. Previously only allowed 2D convolutions (#4815).
* Updated `bcast_qdq_instr` to accept an `axis` parameter for broadcasting 1-D scale/zero-point along the correct dimension (#4521).
* Updated `QLinearConv` bias handling to dequantize bias using the product of input and weight scales before adding to the convolution output (#4521).
* Updated netron output to create an ONNX-like protobuf. Now also includes debug symbols if enabled (#4701).
* Updated python API to allow getting and adding debug symbols from instructions (#4803).
* Refactored ONNX `RNN`, `GRU`, and `LSTM` parsing to use operator builders, expanding the recurrent ops at parse time instead of in the `rewrite_rnn` pass (#4606).
* Changed the GPU `channelwise_conv` kernel to hold weights and accumulate in fp32 before casting to the output type, improving accuracy for fp16 inputs (#4809).

### Resolved issues

* Fixed `simplify_qdq` Q/DQ removal to preserve intervening shape operations and avoid rewrites that change output shapes.
* Fixed a `simplify_reshapes` compilation failure when `find_slice_squeeze` rewrites pointwise operations with singleton scalar inputs by broadcasting scalars to the restored slice dimensions (#5192).
* Restored support for the documented flat {min,max,optimals} JSON format in migraphx-driver's --default-dyn-dim and --dyn-input-dim flags (#4926).
* Fixed ONNX `Where` parsing for dynamic-shape inputs that require broadcasting (including mixed static and dynamic inputs), which previously threw `same_dims: where: Dimensions do not match` (#4925).
* Fixed a regression in `simplify_algebra` where `find_conv_broadcast_input` could trigger `Dimensions do not match` for padded broadcast-convolution rewrites in no-interior spatial cases (#4738).
* Fixed a bug with operators `pack_fp4`, `unpack_fp4`, and the `fuse_mlir` pass handling non-standard input shapes (#4560).
* Fixed an issue in `propagate_precision` pass where precision could be incorrectly propagated across type boundaries (e.g., from integral to floating-point) (#4603).
* Fixed an issue with clip operator when using fp16 input type on opset 6 (#4518).
* Fixed an issue with `reshape_lazy`'s shape computation that was leading to invalid reshapes (#4594).
* Fixed `eliminate_pad` pass bug that was removing nonzero `pad` instructions (#4600).
* Fixed an issue with `convert` output overflowing when converting inf/-inf to integral types (#4669).
* Fixed issue with `find_concat_op` matcher merging converted int32 inputs after bf16/fp16 quant during compilation (#4745).
* Fixed `nonzero` GPU JIT kernel `block_scan` accumulator overflow that silently produced out-of-bounds writes for inputs with more than 255 nonzero elements; widened the predicate to `index_int` (#4919).
* Fixed `scatternd_*` GPU JIT kernel and host reference op to read the `indices` tensor stride-aware (`begin_at`), so non-packed layouts produced by upstream `transpose`/`slice`/`concat` no longer collapse every write into the same output cell (#4919).
* Fixed a regression in `simplify_reshapes` where `find_slice_shape_transforms` could trigger `same_dims: Dimensions do not match` when a slice's shape descriptor absorbed a `multibroadcast` on the sliced axis.
* Fixed a crash in `simplify_reshapes` when a reshape splits an `argmax`/`argmin` reduction axis (#5013).
* Fixed `QLinearConv` parsing for models with a bias and per-tensor weight quantization, which previously threw `same_dims: dequantizelinear: Dimensions do not match` (e.g. `resnet50_int8`); the bias scale is now broadcast to the bias shape before dequantizing (#4969).
* Fixed the GPU problem cache failing to find entries after reload for pooling operator, resulting in redundant re-benchmarking when using a saved `MIGRAPHX_PROBLEM_CACHE` (#4991).
* Fixed `slice_concat_gather` matcher and interaction between same table and cross table gather fusions (#5038).

### Optimized

* Reduced tuning time by scaling the per-candidate benchmark bundle to the candidate's op count (#4989).
* Enabled tensor vectorization for GPU fused `argmin` and `argmax` (`gpu::arg_reduce`) (#4790).
* Replaced Hillis-Steele scan algorithm with a wave-based hierarchical scan, reducing work complexity from O(N log N) to O(N) and synchronization from O(log N) to 2 `__syncthreads()` calls (#4720).
* Optimized fusion for local_window mode of GQA operator (#4617).
* Removed extra assignments and inserts of op names in find_nop_reshapes (#4696).
* Added a new pass to replace convolution with constant broadcast input with a reduced GEMM which improves model compilation time (#4621).
* Implemented JIT compilation for `logsoftmax` by decomposing it into fusible operations (`log`, `exp`, `reduce_max`, `reduce_sum`), enabling kernel fusion (#4630).
* Added early return to avoid unnecessary fill operation if tile sizes out of range (#4514).
* Improved `find_attention` to move evaluable constant inputs inside the operator, allowing rocMLIR to detect causal masks (#4660).
* Added early return for `find_conv_dot_horiz_fusion` matcher based on if operator output size is less than two (#4662).
* Add matcher to simplify_algebra to find and replace pow(x, 2) with mul(x, x) (#4681).
* Add matcher to `fuse_attention` that removes Q/DQ pairs from attention blocks (#4900).
* Added a pass `rewrite_convolution` to rewrite `convolution_backwards` to match the v4r1 algorithm used in MIOpen for performance (#4928).

### Removed

* Removed legacy device implementations for `argmin` and `argmax` in favor of the JIT implementations recently added (#4658).
* Removed `onnx_options::use_dyn_output` after redesign of `NonMaxSuppression` operator (#4893).
* Removed the `rnn`, `gru`, `lstm`, `rnn_last_hs_output`, and `rnn_last_cell_output` operators and the `rewrite_rnn` pass, which operator builders now replace (#4606).

## MIGraphX 2.15 for ROCm 7.2.0

### Added

* Added MXFP4 support for Quark and Brevitas quantized models.
* Added dynamic shape support for DepthToSpace Op.
* Added `bias` and `key_mask_padding` inputs for the `MultiHeadAttention` operator.
* Added GEMM+GEMM fusions.
* Added the `dim_params` input parameter to the `parse_onnx` python call.
* Created an API to query supported ONNX Operators `get_onnx_operators()`.
* Added right pad masking mode for Multihead Attention.
* Added support for Flash Decoding.
* Added Torch-MIGraphX installation instructions.
* Added Operator Builders with supporting documentation.
* Added index range check to the Gather operator.
* Added `log(exp(x)) → x` and `log(a/b) → log(a) - log(b)` algebraic simplifications (#4630).


### Changed

* Updated the Resize operator to support linear mode for Dynamic shapes.
* Switch to `--input-dim` instead of `--batch`  to set any dynamic dimensions when using `migraphx-driver`.
* Different stride sizes are now supported in ONNX `if` branches.
* ONNX version change to 1.18.0 to support PyTorch 2.9.
* Refactor GroupQueryAttention.
* Enable PipelineRepoRef parameter in CI.
* Hide LLVM symbols that come from ROCmlir and provide option for stripping in release mode.
* Model compilation failures now produce an mxr file for debugging the failure.
* Bump SQlite3 to 3.50.4.


### Resolved issues

* Fixed an issue in `propagate_precision` pass where precision could be incorrectly propagated across type category boundaries (e.g., from integral to floating-point types).
* Quiet nrvo and noreturn warnings (#4429).
* Fixed `pointwise: Wrong number of arguments` error when quantizing certain models to `int8` (#4398).
* TopK exception bugfix (#4329).
* Updated SD3 example for change in optimum-onnx[onnxruntime] (#4344).
* Fixed an issue with Torch-MIGraphX where the model compilation would fail (#4388)
* Fixed an issue where a reduction was broadcast with different dimensions than the input (#4408).
* Resolved a path name issue stopping some files being created on Windows for debugging (#4420).
* Fix "reduce_sum: axes: value out of range" error in simplify_reshapes (#4443).
* Updated README `rbuild` installation instructions to use python venv to avoid warning (#4405).
* Ensured directories exist when generating files for debugging (#4383).
* Resolved a compilation hang issue (#4428).


### Optimized

* Converted the `LRN` operator to an optimized `pooling` operator.
* Streamlined the `find_matches` function.
* Reduce the number of splits used for `split_reduce`.
* Improve layout propagation in poinwise fusion when using broadcasted inputs.


### Removed



## MIGraphX 2.14 for ROCm 7.1.0

### Added

* Added Python 3.13 support.
* Added PyTorch wheels to the Dockerfile.
* Added Python API for returning serialized bytes.
* Added `fixed_pad` operator for padding dynamic shapes to the maximum static shape.
* Added matcher to upcast base `Softmax` operations.
* Added support for the `convolution_backwards` operator through rocMLIR.
* Added `LSE` output to attention fusion.
* Added flags to `EnableControlFlowGuard` due to BinSkim errors.
* Added new environment variable documentation and reorganized structure.
* Added `stash_type` attribute for `LayerNorm` and expanded test coverage.
* Added operator builders (phase 2).
* Added `MIGRAPHX_GPU_HIP_FLAGS` to allow extra HIP compile flags.

### Changed

* Updated C API to include `current()` caller information in error reporting.
* Updated documentation dependencies:
  * **rocm-docs-core** bumped from 1.21.1 → 1.25.0 across releases.
  * **Doxygen** updated to 1.14.0.
  * **urllib3** updated from 2.2.2 → 2.5.0.
* Updated `src/CMakeLists.txt` to support `msgpack` 6.x (`msgpack-cxx`).
* Updated model zoo test generator to fix test issues and add summary logging.
* Updated `rocMLIR` and `ONNXRuntime` mainline references across commits.
* Updated module sorting algorithm for improved reliability.
* Restricted FP8 quantization to `dot` and `convolution` operators.
* Moved ONNX Runtime launcher script into MIGraphX and updated build scripts.
* Simplified ONNX `Resize` operator parser for correctness and maintainability.
* Updated `any_ptr` assertion to avoid failure on default HIP stream.
* Print kernel and module information on compile failure.

### Resolved issues

* Fixed error in `MIGRAPHX_GPU_COMPILE_PARALLEL` documentation (#4337).
* Fixed rocMLIR `rewrite_reduce` issue (#4218).
* Fixed bug with `invert_permutation` on GPU (#4194).
* Fixed compile error when `MIOPEN` is disabled (missing `std` includes) (#4281).
* Fixed ONNX `Resize` parsing when input and output shapes are identical (#4133, #4161).
* Fixed issue with MHA in attention refactor (#4152).
* Fixed synchronization issue from upstream ONNX Runtime (#4189).
* Fixed spelling error in “Contiguous” (#4287).
* Fixed tidy complaint about duplicate header (#4245).
* Fixed `reshape`, `transpose`, and `broadcast` rewrites between pointwise and reduce operators (#3978).
* Fixed extraneous include file in HIPRTC-based compilation (#4130).
* Fixed CI Perl dependency issue for SLES builds (#4254).
* Fixed compiler warnings for ROCm 7.0 of ``error: unknown warning option '-Wnrvo'``(#4192).

### Optimized

* Reduced nested visits in reference operators to improve compile time.
* Avoided dynamic memory allocation during kernel launches.
* Removed redundant NOP instructions for GFX11/12 platforms.
* Improved `Graphviz` output (node color and layout updates).
* Optimized interdependency checking during compilation.
* Skip hipBLASLt solutions requiring workspace size larger than 128 MB for efficient memory utilization.

### Removed

* Removed Perl dependency from SLES builds.
* Removed redundant includes and unused internal dependencies.


## MIGraphX 2.13 for ROCm 7.0.0

### Added

* Support for OCP `FP8` on AMD Instinct MI350X accelerators.
* Support for PyTorch 2.7 via Torch-MIGraphX.
* Support for the Microsoft ONNX Contrib Operators (Self) Attention, RotaryEmbedding, QuickGelu, BiasAdd, BiasSplitGelu, SkipLayerNorm.
* Support for Sigmoid and AddN TensorFlow operators.
* Added GroupQuery Attention support for LLMs.
* Added support for edge mode in the ONNX Pad operator.
* Added ONNX runtime Python driver.
* Added FLUX e2e example.
* Added C++ and Python APIs to save arguments to a graph as a msgpack file, and then read the file back.
* Added rocMLIR fusion for kv-cache attention.
* Introduced a check for file-write errors.

### Changed

* `quantize_bf16` for quantizing the model to `BF16` has been made visible in the MIGraphX user API.
* Print additional kernel/module information in the event of compile failure.
* Use hipBLASLt instead of rocBLAS on newer GPUs.
* 1x1 convolutions are now rewritten to GEMMs.
* `BF16::max` is now represented by its encoding rather than its expected value.
* Direct warnings now go to `cout` rather `cerr`.
* `FP8` uses hipBLASLt rather than rocBLAS.
* ONNX models are now topologically sorted when nodes are unordered.
* Improved layout of Graphviz output.
* Enhanced debugging for migraphx-driver: consumed environment variables are printed, timestamps and duration are added to the summary.
* Add a trim size flag to the verify option for migraphx-driver.
* Node names are printed to track parsing within the ONNX graph when using the `MIGRAPHX_TRACE_ONNX_PARSER` flag.
* Update accuracy checker to output test data with the `--show-test-data` flag.
* The `MIGRAPHX_TRACE_BENCHMARKING` option now allows the problem cache file to be updated after finding the best solution. 

### Removed

* `ROCM_USE_FLOAT8` macro.
* The BF16 GEMM test was removed for Navi21, as it is unsupported by rocBLAS and hipBLASLt on that platform.

### Optimized

* Use common average in `compile_ops` to reduce run-to-run variations when tuning.
* Improved the performance of the TopK operator.
* Conform to a single layout (NHWC or NCHW) during compilation rather than combining two.
* Slice Channels Conv Optimization (slice output fusion)
* Horizontal fusion optimization after pointwise operations.
* Reduced the number of literals used in `GridSample` linear sampler. 
* Fuse multiple outputs for pointwise operations.
* Fuse reshapes on pointwise inputs for MLIR output fusion.
* MUL operation not folded into the GEMM when the GEMM is used more than once.
* Broadcast not fused after convolution or GEMM MLIR kernels.
* Avoid reduction fusion when operator data-types mismatch.

### Resolved issues

* Compilation workaround ICE in clang 20 when using `views::transform`.
* Fix bug with `reshape_lazy` in MLIR.
* Quantizelinear fixed for Nearbyint operation.
* Check for empty strings in ONNX node inputs for operations like Resize.
* Parse Resize fix: only check `keep_aspect_ratio_policy` attribute for sizes input.
* Nonmaxsuppression: fixed issue where identical boxes/scores not ordered correctly.
* Fixed a bug where events were created on the wrong device in a multi-gpu scenario.
* Fixed out of order keys in value for comparisons and hashes when caching best kernels.
* Fixed Controlnet MUL types do not match error.
* Fixed check for scales if ROI input is present in Resize operation.
* Einsum: Fixed a crash on empty squeeze operations.

## MIGraphX 2.12 for ROCm 6.4.0

### Added

* Support for gfx1200 and gfx1201
* hipBLASLt support for contiguous transpose GEMM fusion and GEMM pointwise fusions for improved performance
* Support for hardware specific FP8 datatypes (FP8 OCP and FP8 FNUZ)
* Add support for the BF16 datatype
* ONNX Operator Support for `com.microsoft.MultiHeadAttention`, `com.microsoft.NhwcConv`, and `com.microsoft.MatMulIntgerFloat`
* migraphx-driver can now produce output for use with Netron
* migraphx-driver now includes a `time` parameter (similar to `perf`) that is more accurate for very fast kernels
* An end-to-end Stable Diffusion 3 example with option to disable T5 encoder on VRAM-limited GPUs has been added
* Added support to track broadcast axes in `shape_transform_descriptor`
* Added support for unsigned types with `rocMLIR`
* Added a script to convert mxr files to ONNX models
* Added the `MIGRAPHX_SET_GEMM_PROVIDER` environment variable to choose between rocBLAS and hipBLASLt. Set `MIGRAPHX_SET_GEMM_PROVIDER` to `rocblas` to use rocBLAS, or to `hipblaslt` to use hipBLASLt.


### Changed

* With the exception of gfx90a, switched to using hipBLASLt instead of rocBLAS
* Included the min/max/median of the `perf` run as part of the summary report
* Enable non-packed inputs for `rocMLIR`
* Always output a packed type for q/dq after determining non-packed tensors were inefficient
* Even if using NHWC, MIGraphX will always convert group convolutions to NCHW for best performance 
* Renamed the `layout_nhwc` to `layout_convolution` and ensured that either the weights are the same layout as the inputs or set the input and weights to NHWC
* Minimum version of Cmake is now 3.27


### Removed

* Removed `fp8e5m2fnuz` rocBLAS support
* `__AMDGCN_WAVEFRONT_SIZE` has been deprecated.
* Removed a warning that printed to stdout when using FP8 types
* Remove zero point parameter for dequantizelinear when its zero


### Optimized

* Prefill buffers when MLIR produces a multioutput buffer
* Improved the resize operator performance which should improve overall performance of models that use it
* Allow the `reduce` operator to be split across an axis to improve fusion performance.  The `MIGRAPHX_SPLIT_REDUCE_SIZE` environment variable has been added to allow the minimum size of the reduction to be adjusted for a possible model specific performance improvement
* Added `MIGRAPHX_DISABLE_PASSES` environment variable for debugging
* Added `MIGRAPHX_MLIR_DUMP` environment variable to be set to a folder where individual final rocMLIR modules can be saved for investigation
* Improved the C++ API to allow onnxruntime access to fp8 quantization



### Resolved Issues

* Fixed multistream execution with larger models (#3757)
* Peephole LSTM Error (#3768)
* Fixed BertSquad example that could include a broken tokenizers package (#3556)
* Fixed Attention fusion ito not error with a shape mismatch when a trailing pointwise contains a literal (#3758)
* Fixed instruction::replace() logic to handle more complex cases (#3574)
* MatMulNBits could fail with a shape error (#3698)
* Fixed a bug were some models could fail to compile with an error `flatten: Shapes are not in standard layout` (#3579)



## MIGraphX 2.11 for ROCm 6.3.0

### Added

* Initial code to run on Windows
* Support for gfx120x GPU
* Support for FP8, and INT4
* Support for the Log2 internal operator
* Support for the GCC 14 compiler
* The BitwiseAnd, Scan, SoftmaxCrossEntropyLoss, GridSample, and NegativeLogLikelihoodLoss ONNX operators
* The MatMulNBits, QuantizeLinear/DequantizeLinear, GroupQueryAttention, SkipSimplifiedLayerNormalization, and SimplifiedLayerNormalization Microsoft Contrib operators
* Dynamic batch parameter support to OneHot operator
* Split-K as an optional performance improvement
* Scripts to validate ONNX models from the ONNX Model Zoo
* GPU Pooling Kernel
* --mlir flag to the migraphx-driver program to offload entire module to rocMLIR
* Fusing split-reduce with MLIR
* Multiple outputs for the MLIR + Pointwise fusions
* Pointwise fusions with MLIR across reshape operations
* MIGRAPHX_MLIR_DUMP environment variable to dump MLIR modules to MXRs
* The 3 option to MIGRAPHX_TRACE_BENCHMARKING to print the MLIR program for improved debug output
* MIGRAPHX_ENABLE_HIPBLASLT_GEMM environment variable to call hipBlasLt libraries
* MIGRAPHX_VERIFY_DUMP_DIFF to improve the debugging of accuracy issues
* reduce_any and reduce_all options to the Reduce operation via Torch MIGraphX
* Examples for RNNT, and ControlNet


### Changed

* Switched to MLIR's 3D Convolution operator.
* MLIR is now used for Attention operations by default on gfx942 and newer ASICs.
* Names and locations for VRM specific libraries have changed.
* Use random mode for benchmarking GEMMs and convolutions.
* Python version is now printed with an actual version number.


### Removed

* Disabled requirements for MIOpen and rocBlas when running on Windows.
* Removed inaccurate warning messages when using exhaustive-tune.
* Remove the hard coded path in MIGRAPHX_CXX_COMPILER allowing the compiler to be installed in different locations.


### Optimized

* Improved:
    * Infrastructure code to enable better Kernel fusions with all supported data types
    * Subsequent model compile time by creating a cache for already performant kernels
    * Use of Attention fusion with models
    * Performance of the Softmax JIT kernel and of the Pooling operator
    * Tuning operations through a new 50ms delay before running the next kernel
    * Performance of several convolution based models through an optimized NHWC layout
    * Performance for the FP8 datatype
    * GPU utilization
    * Verification tools
    * Debug prints
    * Documentation, including gpu-driver utility documentation
    * Summary section of the migraphx-driver perf command
* Reduced model compilation time
* Reordered some compiler passes to allow for more fusions
* Preloaded tiles into LDS to improve performance of pointwise transposes
* Exposed the external_data_path property in onnx_options to set the path from onnxruntime


### Resolved Issues

* Fixed a bug with gfx1030 that overwrote dpp_reduce.
* Fixed a bug in 1arg dynamic reshape that created a failure.
* Fixed a bug with dot_broadcast and inner_broadcast that caused compile failures.
* Fixed a bug where some configs were failing when using exhaustive-tune.
* Fixed the ROCM Install Guide URL.
* Fixed an issue while building a whl package due to an apostrophe.
* Fixed the BERT Squad example requirements file to support different versions of Python.
* Fixed a bug that stopped the Vicuna model from compiling.
* Fixed failures with the verify option of migraphx-driver that would cause the application to exit early.


## MIGraphX 2.10 for ROCm 6.2.0

### Additions

* Added support for ONNX Runtime MIGraphX EP on Windows
* Added FP8 Python API 
* Added examples for SD 2.1 and SDXL
* Improved Dynamic Batch to support BERT
* Added a `--test` flag in migraphx-driver to validate the installation
* Added support for ONNX Operator: Einsum
* Added uint8 support in ONNX Operators
* Added fusion for group convolutions
* Added rocMLIR conv3d support 
* Added rocgdb to the Dockerfile


### Optimizations

* Improved ONNX Model Zoo coverage
* Reorganized memcpys with ONNX Runtime to improve performance
* Replaced scaler multibroadcast + unsqueeze with just a multibroadcast
* Improved MLIR kernel selection for multibroadcasted GEMMs
* Improved details of the perf report
* Enable mlir by default for GEMMs with small K
* Allow specifying dot or convolution fusion for mlir with environmental flag
* Improve performance on small reductions by doing multiple reduction per wavefront 
* Add additional algebraic simplifications for mul-add-dot  sequence of operations involving constants
* Use MLIR attention kernels in more cases
* Enables MIOpen and CK fusions for MI300 gfx arches
* Support for QDQ quantization patterns from Brevitas which have explicit cast/convert nodes before and after QDQ pairs
* Added Fusion of "contiguous + pointwise" and "layout + pointwise" operations which may result in performance gains in certain cases
* Added Fusion for "pointwise + layout" and "pointwise + contiguous" operations which may result in performance gains when using NHWC layout
* Added Fusion for "Pointwise + concat" operation which may help in performance in certain cases
* Fixes a bug in "concat + pointwise" fusion where output shape memory layout wasn't maintained 
* Simplifies "slice + concat" pattern in SDXL UNet
* eliminates ZeroPoint/Shift in QuantizeLinear or DeQuantizeLinear ops if zero points values are zeros
* Improved inference performance by fusing Reduce to Broadcast
* Added additional information when printing the perf report
* Improve scalar fusions when not all strides are 0
* Added support for multi outputs in pointwise ops
* Improve reduction fusion with reshape operators
* Use the quantized output when an operator is used again


### Resolved issues

* Super Resolution model verification failed with FP16
* Suppressed confusing messages when compiling the model
* Mod operator failed to compile with int8 and int32 inputs
* Prevented spawning too many threads for constant propagation when parallel STL is not enabled
* Fixed a bug when running migraphx-driver with the --run 1 option
* Layernorm Accuracy fix: calculations in FP32
* Update Docker generator script to ROCm 6.1 to point at Jammy
* Floating Point exception fix for dim (-1) in reshape operator
* Fixed issue with int8 accuracy and models which were failing due to requiring a fourth bias input
* Fixed missing inputs not previously handled for quantized bias for the weights, and data values of the input matrix
* Fixed order of operations for int8 quantization which were causing inaccuracies and slowdowns
* Removed list initializer of prefix_scan_sum which was causing issues during compilation and resulting in the incorrect constructor to be used at compile
* Fixed the MIGRAPHX_GPU_COMPILE_PARALLEL flag to enable users to control number of threads used for parallel compilation



### Changes

* Changed default location of libraries with release specific ABI changes
* Reorganized documentation in GitHub


### Removals

* Removed the `--model` flag with migraphx-driver



## MIGraphX 2.9 for ROCm 6.1.0

### Additions

* Added beta version of FP8, functional, not performant
* Created a dockerfile with MIGraphX+ONNX Runtime EP+Torch
* Added support for the `Hardmax`, `DynamicQuantizeLinear`, `Qlinearconcat`, `Unique`, `QLinearAveragePool`, `QLinearSigmoid`, `QLinearLeakyRelu`, `QLinearMul`, `IsInf` operators
* Created web site examples for `Whisper`, `Llama-2`, and `Stable Diffusion 2.1`
* Created examples of using the ONNX Runtime MIGraphX Execution Provider with the `InceptionV3` and `Resnet50` models
* Updated operators to support ONNX Opset 19
* Enable fuse_pointwise and fuse_reduce in the driver
* Add support for dot-(mul)-softmax-dot offloads to MLIR
* Added Blas auto-tuning for GEMMs
* Added dynamic shape support for the multinomial operator
* Added fp16 to accuracy checker
* Added initial code for running on Windows OS

### Optimizations

* Improved the output of migraphx-driver command
* Documentation now shows all environment variables
* Updates needed for general stride support
* Enabled Asymmetric Quantization
* Added ScatterND unsupported reduction modes
* Rewrote softmax for better performance
* General improvement to how quantization is performed to support INT8
* Used problem_cache for gemm tuning
* Improved performance by always using rocMLIR for quantized convolution
* Improved group convolutions by using rocMLIR
* Improved accuracy of fp16 models
* ScatterElements unsupported reduction
* Added concat fusions
* Improved INT8 support to include UINT8
* Allow reshape ops between dq and quant_op
* Improve dpp reductions on navi
* Have the accuracy checker print the whole final buffer
* Added support for handling dynamic Slice and ConstantOfShape ONNX operators
* Add support for the dilations attribute to Pooling ops
* Add layout attribute support for LSTM operator
* Improved performance by removing contiguous for reshapes
* Handle all slice input variations
* Add scales attribute parse in upsample for older opset versions
* Added support for uneven Split operations
* Improved unit testing to run in python virtual environments

### Resolved issues

* Fixed outstanding issues in autogenerated documentation
* Update model zoo paths for examples
* Fixed promote_literals_test by using additional if condition
* Fixed export API symbols from dynamic library
* Fixed bug in pad operator from dimension reduction
* Fixed using the LD to embed files and enable by default when building shared libraries on linux
* fixed get_version()
* Fixed Round operator inaccuracy
* Fixed wrong size check when axes not present for slice
* Set the .SO version correctly


### Changes

* Cleanup LSTM and RNN activation functions
* Placed gemm_pointwise at a higher priority than layernorm_pointwise
* Updated README to mention the need to include GPU_TARGETS when building MIGraphX


### Removals

* Removed unused device kernels from Gather and Pad operators
* Removed int8x4 format



## MIGraphX 2.8 for ROCm 6.0.0

### Additions

* Support for MI300 GPUs
* Support for TorchMIGraphX via PyTorch
* Boosted overall performance by integrating rocMLIR
* INT8 support for ONNX Runtime
* Support for ONNX version 1.14.1
* Added new operators: `Qlinearadd`, `QlinearGlobalAveragePool`, `Qlinearconv`, `Shrink`, `CastLike`,
  and `RandomUniform`
* Added an error message for when `gpu_targets` is not set during MIGraphX compilation
* Added parameter to set tolerances with `migraphx-driver` verify
* Added support for MXR files > 4 GB
* Added `MIGRAPHX_TRACE_MLIR` flag
* BETA added capability for using ROCm Composable Kernels via the `MIGRAPHX_ENABLE_CK=1`
  environment variable

### Optimizations

* Improved performance support for INT8
* Improved time precision while benchmarking candidate kernels from CK or MLIR
* Removed contiguous from reshape parsing
* Updated the `ConstantOfShape` operator to support Dynamic Batch
* Simplified dynamic shapes-related operators to their static versions, where possible
* Improved debugging tools for accuracy issues
* Included a print warning about `miopen_fusion` while generating `mxr`
* General reduction in system memory usage during model compilation
* Created additional fusion opportunities during model compilation
* Improved debugging for matchers
* Improved general debug messages

### Resolved issues

* Fixed scatter operator for nonstandard shapes with some models from ONNX Model Zoo
* Provided a compile option to improve the accuracy of some models by disabling Fast-Math
* Improved layernorm + pointwise fusion matching to ignore argument order
* Fixed accuracy issue with `ROIAlign` operator
* Fixed computation logic for the `Trilu` operator
* Fixed support for the DETR model

### Changes

* Changed MIGraphX version to 2.8
* Extracted the test packages into a separate deb file when building MIGraphX from source

### Removals

* Removed building Python 2.7 bindings

## MIGraphX 2.7 for ROCm 5.7.0

### Additions

* hipRTC no longer requires dev packages for MIGraphX runtime and allows the ROCm install to be in a
   different directory than build time
* Added support for multi-target execution
* Added Dynamic Batch support with C++/Python APIs
* Added `migraphx.create_argument` to Python API
* Added dockerfile example for Ubuntu 22.04
* Added TensorFlow supported ops in driver similar to exist onnx operator list
* Added a MIGRAPHX_TRACE_MATCHES_FOR env variable to filter the matcher trace
* Improved debugging by printing max,min,mean and stddev values for TRACE_EVAL = 2
* You can now use the ` fast_math` flag instead of `ENV` for GELU
* Print message from driver if offload copy is set for compiled program

### Optimizations

* Optimized for ONNX Runtime 1.14.0
* Improved compile times by only building for the GPU on the system
* Improved performance of pointwise/reduction kernels when using NHWC layouts
* Loaded specific version of the `migraphx_py` library
* Annotated functions with the block size so the compiler can do a better job of optimizing
* Enabled reshape on nonstandard shapes
* Used half HIP APIs to compute max and min
* Added support for broadcasted scalars to unsqueeze operator
* Improved multiplies with dot operator
* Handled broadcasts across dot and concat
* Added verify namespace for better symbol resolution

### Resolved issues

* Resolved accuracy issues with FP16 resnet50
* Updated cpp generator to handle inf from float
* Fixed assertion error during verify and made DCE work with tuples
* Fixed convert operation for NaNs
* Fixed shape typo in API test
* Fixed compile warnings for shadowing variable names
* Added missing specialization for the `nullptr` hash function

### Changes

* Bumped version of half library to 5.6.0
* Bumped CI to support ROCm 5.6
* Made building tests optional
* Replaced `np.bool` with `bool` per NumPy request

### Removals

* Removed int8x4 rocBlas calls due to deprecation
* Removed `std::reduce` usage because not all operating systems support it

## MIGraphX 2.5 for ROCm 5.5.0

### Additions

* Y-Model feature will store tuning information with the optimized model
* Added Python 3.10 bindings
* Accuracy checker tool based on ONNX runtime
* ONNX operators parse_split, and Trilu
* Build support for ROCm MLIR
* Added the `migraphx-driver` flag to print optimizations in Python (--python)
* Added JIT implementation of the Gather and Pad operators, which results in better handling for
  larger tensor sizes

### Optimizations

* Improved performance of Transformer-based models
* Improved performance of the `Pad`, `Concat`, `Gather`, and `Pointwise` operators
* Improved ONNX/pb file loading speed
* Added a general optimize pass that runs several passes, such as `simplify_reshapes`, algebra, and DCE
  in a loop

### Resolved issues

* Improved parsing for TensorFlow Protobuf files
* Resolved various accuracy issues with some ONNX models
* Resolved a gcc-12 issue with MIVisionX
* Improved support for larger sized models and batches
* Use `--offload-arch` instead of `--cuda-gpu-arch` for the HIP compiler
* Changes inside JIT to use float accumulator for large reduce ops of half type to avoid overflow
* Changes inside JIT to temporarily use cosine to compute sine function

### Changes

* Changed version and location of third-party build dependencies in order to pick up fixes
