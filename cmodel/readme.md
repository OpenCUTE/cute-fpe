# C-model Guide

The C-model computes a single FPE output element in software: it accumulates the A/B products and adds C, applying block scales to A and B when the format requires them. It produces reference results for RTL and GEMM tests. On a supported NVIDIA GPU, it can also compare those results with hardware MMA.

When calling `all_fmac_test` directly, `--dtype` selects a **C-model dtype ID**, which can differ from the RTL opcode. For example, unscaled FP6 RTL opcodes `20/21` map to C-model dtype IDs `50/44`, respectively. See the [full mapping](../rtl_cmodel_compare/README.md#rtl-opcodes-and-c-model-dtypes).

## Sources and Scripts

| File | Role |
| --- | --- |
| [all_fmac_test.cu](necessary_source/all_fmac_test.cu) | Command-line entry point for type selection, random vectors, tests, and replay |
| [mma_descriptor.h](necessary_source/mma_descriptor.h) | Format, instruction shape, and scale metadata for each C-model dtype |
| [fmac.h](necessary_source/fmac.h) | Reference multiplication, alignment, accumulation, and result packing; provides `mymac()` and `mymac_scale()` |
| [gendata.h](necessary_source/gendata.h) | Generates inputs, dispatches the reference computation, writes data, and records mismatches |
| [FloatDecode.h](necessary_source/FloatDecode.h) | Floating-point field decoding and helper operations |
| [nv_mac.h](necessary_source/nv_mac.h), [mma_kernel.h](necessary_source/mma_kernel.h) | Operand packing and CUDA MMA kernels for the NVIDIA path |
| [FileManager.h](necessary_source/FileManager.h) | Binary and text file I/O |
| [myrandom.h](necessary_source/myrandom.h), [random_allinone.h](necessary_source/random_allinone.h) | Random data generation for the supported formats |
| [Makefile](necessary_source/Makefile) | Build targets for the software and NVIDIA paths, vector generation, and batch regression |
| [run_rtl_nvidia_256b_regression.sh](run_rtl_nvidia_256b_regression.sh) | Compares the 256-bit C-model with NVIDIA MMA for dtypes mapped from RTL opcodes `0–18`; does not compile RTL |

## Run the Software Model

Start from the **cute-fpe repository root**. The default build, `NVIDIA_ON=0`, runs on the CPU and requires neither CUDA nor a GPU.

```bash
cd cmodel/necessary_source
make build NVIDIA_ON=0
./all_fmac_test --list-dtypes
mkdir -p output_data scale_output_data
./all_fmac_test --dtype 9 --bitsize 256 --vec-count 100 \
    --seed 1 --seed-mode per_vec
```

| Option | What it does |
| --- | --- |
| `--dtype N` | Selects one C-model dtype. Use `--list-dtypes` to see the available IDs. |
| `--bitsize N` | Sets the input vector width in bits, defaulting to 512. |
| `--vec-start N`, `--vec-count N` | Set the first vector index and the number of vectors. Specify the count explicitly for quick checks. |
| `--seed N --seed-mode per_vec` | Uses a fixed seed so a vector can be reproduced with the same dtype, width, and vector index. |
| `--int4-k N` | For dtypes `15–18` only, sets the dot-product length in 4-bit elements. For example, use `--int4-k 64` for a full 256-bit RTL input. Dump names include `_k<N>`. |
| `--output-fp16` | Uses FP16 accumulation and output where supported, such as dtype `1` and `32–56`. Standalone RTL comparison uses the default FP32 or INT32 result. |
| `--stop-on-mismatch` | Stops after the first mismatch during hardware comparison or debugging. |

This build generates software reference results. A `finished with no mismatches` message does not imply a comparison with NVIDIA hardware. `--validate-reference` does not enable CUDA in a CPU-only build.

For batch vector generation, set `DTYPES` and `VEC_COUNT`. This example overrides the Makefile's default 128-bit input adaptation and explicitly generates 256-bit inputs. The data is written to `test_output_data/` and `test_scale_output_data/`.

```bash
make gen_data DTYPES="9 10 50" VEC_COUNT=100 \
    GEN_ENV= GEN_ARGS="--bitsize 256 --seed 1 --seed-mode per_vec"
```

## Compare with NVIDIA MMA

Run the following from `cmodel/necessary_source/`. You need `nvcc`, CUTLASS headers, and an NVIDIA GPU that supports the selected MMA instructions. The Makefile defaults to `CUDA_HOME=/usr/local/cuda`, `CUDA_ARCH=120a`, and `CUTLASS_DIR=$HOME/cutlass`. Override these values in the `make` command if your setup differs.

```bash
make check_gpu
make build NVIDIA_ON=1 FMAC_DUMP_OUTPUT=0
FMAC_DUMP_MISMATCH_INPUT=1 ./all_fmac_test \
    --dtype 9 --bitsize 256 --vec-count 1000 \
    --seed 1 --seed-mode per_vec --stop-on-mismatch
```

Check the `CUDA device 0: ...` startup message and the test result. If a mismatch occurs, `First mismatch summary` shows the dtype, vector index, software result (`my`), and hardware result (`nv`). MXINT4 (dtype `19`) has no native NVIDIA MMA equivalent in this flow. Verify it with the [standalone RTL and C-model test](../rtl_cmodel_compare/README.md).

The predefined batch targets are `test_nv_fp32_128b`, `test_nv_fp32_256b`, `test_nv_fp16_128b`, and `test_nv_fp16_256b`. They check GPU access, build the CUDA version, and group logs by dtype. The 128-bit targets set `TOPOLOGY_128_INPUT=1`. For example:

```bash
make test_nv_fp32_256b VEC_COUNT=1000
make show_test_logs
```

You can also run the batch comparison from the **cute-fpe repository root** using the RTL opcode mapping. The script passes `--bitsize 256` to the C-model and does not run an RTL simulator. It defaults to 100 million vectors per dtype; start with a smaller count.

```bash
nv_run_dir=$(mktemp -d)
VECTOR_COUNT=1000 SEED=1 RUN_DIR="$nv_run_dir" \
    bash cmodel/run_rtl_nvidia_256b_regression.sh
cat "$nv_run_dir/status.tsv"
```

Check `status.tsv`, `mapping.tsv`, and the per-dtype logs in the output directory. `status.tsv` reports `PASS`, `MISMATCH`, `ERROR`, or `INVALID_NO_NVIDIA_MMA` for each case. The script's exit code alone does not establish that all cases passed. Its mapping covers only RTL opcodes `0–18`. To check unscaled FP6 separately, pass C-model dtype `50` or `44` to `all_fmac_test`.

## Data Files and Replay

`make build` enables file output by default. Create the output directories you need before running the program directly. `FMAC_DUMP_OUTPUT=0` disables vector dumps. Rebuild with `FMAC_DUMP_ALL=1` for more complete text, hexadecimal, binary, and intermediate data.

| Default directory | Contents |
| --- | --- |
| `output_data/` | A, B, and C inputs and D reference outputs. Binary files commonly end in `_double.bin.log`. |
| `scale_output_data/` | A/B scales. Unscaled dtypes share the `data_for_no_scale.bin.log` placeholder. |
| `debug_data/` | `mant_align_*.txt.log` and `mant_sum_*.txt.log` when intermediate tracing is enabled. |

`--replay-vec` reads a previously saved input. Use the same dtype, bit width, output format, and `--int4-k` (if applicable) as in the original run, and keep the input files in the directories configured for the program. For example, generate and replay the first input from `cmodel/necessary_source/`:

```bash
make build NVIDIA_ON=0 FMAC_DUMP_OUTPUT=1 FMAC_DUMP_ALL=1
mkdir -p output_data scale_output_data debug_data
./all_fmac_test --dtype 9 --bitsize 256 --vec-count 10 --seed 1 --seed-mode per_vec
FMAC_TRACE_INTERMEDIATE=1 ./all_fmac_test --dtype 9 --bitsize 256 --replay-vec 0
```

Use `mant_align` to inspect exponents and the bits kept or discarded by right shifts. Use `mant_sum` to inspect partial sums and final accumulation. Set `FMAC_TRACE_DIR` to write trace files to a different directory. If the original input was not saved, regenerate it with `--seed-mode per_vec --vec-start N --vec-count 1` and the original seed and format settings.

NVFP4 uses one scale per 16 elements, while MXFP4 and MXINT4 use one per 32 elements. The RTL input stream packs the first 4-bit element into the low nibble of each byte. Use [prepare_vectors.py](../rtl_cmodel_compare/scripts/prepare_vectors.py) to place the values on the RTL buses and generate testbench inputs.
