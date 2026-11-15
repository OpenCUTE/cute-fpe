# CUTE SV FPE

This repository provides the SystemVerilog floating-point and integer processing unit (FPE) used by the CUTE matrix engine, along with its C-model and verification tools. The FPE implements a single processing element's datapath. Task scheduling, data movement, and the matrix array are handled in the parent CUTE repository.

**Paper artifacts:** See the [`iccd2026` branch](https://github.com/OpenCUTE/cute-fpe/tree/iccd2026) for the code and reproduction instructions accompanying the ICCD 2026 paper.

## Repository Layout

| Path | Contents |
| --- | --- |
| [rtl/](rtl/readme.md) | Nine-stage SystemVerilog pipeline, flat compilation directory, interface adapter, and RTL synchronization script |
| [cmodel/](cmodel/readme.md) | Reference computation, random vector generation, input replay, and optional comparison with NVIDIA MMA |
| [FReducePE.scala](fpe/src/main/scala/top/FReducePE.scala) | CUTE's Chisel interface; generates the SystemVerilog configuration header and connects the FPE |
| [rtl_cmodel_compare/](rtl_cmodel_compare/README.md) | Standalone RTL and C-model comparison using Verilator |

## Choose a Workflow

| Goal | Entry point | FPE configuration source |
| --- | --- | --- |
| Build and run the full CUTE SoC simulator | Build and test scripts in the parent CUTE repository | The selected CUTE hardware configuration |
| Verify the FPE RTL independently | `make -C rtl_cmodel_compare run` | `RTL_BITSIZE`, defaults to 512 |
| Generate reference vectors or compare with an NVIDIA GPU | `cmodel/necessary_source/Makefile` | C-model command-line options |

### Build the Full CUTE Simulator

From the **CUTE root directory** with the Chipyard environment set up, use the existing build command. CUTE supplies the FPE configuration automatically. No extra FPE arguments or manual edits to `defines.sv` are needed.

```bash
./scripts/build-simulator.sh
# Or explicitly select an existing CUTE hardware configuration.
./scripts/build-simulator.sh CUTE4TopsSCP64Config
```

`CUTE2TopsSCP64Config` uses a 256-bit FPE with 32-bit A and B scale buses. `CUTE4TopsSCP64Config` uses a 512-bit FPE with 64-bit scale buses. The width is set when the simulator is generated and compiled. Build the two configurations sequentially if you use the same checkout. See the [RTL guide](rtl/readme.md) for the parameters and generated files.

The parent CUTE checkout must use a `cute-fpe` submodule revision containing this implementation, with matching ISA definitions and interfaces. Updating a separate `cute-fpe` checkout does not change the version used by the parent.

To run an already compiled RISC-V test program, use the same configuration name as in the build:

```bash
./scripts/run-simulator-test.sh CUTE4TopsSCP64Config /path/to/test.riscv
```

### End-to-End GEMM Verification with the SDK

Run these commands from the **CUTE root directory**. Make sure `cute-sdk/tools/run_sv_fpe_gemm.py` and the corresponding Chipyard `CMLDebugConfig` are available. The runner generates the expected D values with the C-model, cross-compiles a RISC-V test, runs the CUTE simulator, and checks the CMemoryLoader writeback with the SDK's `memverify` tool. This exercises task scheduling, data movement, and writeback in addition to the FPE datapath.

Start with one 256-bit NVFP4 case:

```bash
./scripts/build-simulator.sh CUTE2TopsSCP64CMLDebugConfig
python3 cute-sdk/tools/run_sv_fpe_gemm.py \
    --config CUTE2TopsSCP64CMLDebugConfig --dtype 9 --bias random
```

Once that case runs, choose a mode for the coverage you need:

```bash
# 256-bit: run CUTE opcodes 0–19 in order.
python3 cute-sdk/tools/run_sv_fpe_gemm.py \
    --config CUTE2TopsSCP64CMLDebugConfig --all-dtypes

# 256-bit: submit eight GEMM tasks back to back to check FIFO and task switching.
python3 cute-sdk/tools/run_sv_fpe_gemm.py \
    --config CUTE2TopsSCP64CMLDebugConfig --batch --batch-mode 0

# Extended regression: run both the 256-bit and 512-bit configurations.
python3 cute-sdk/tools/run_sv_fpe_gemm.py --extended

# Export single-PE vectors from a generated NVFP4 batch case for standalone replay.
python3 cute-sdk/tools/run_sv_fpe_gemm.py \
    --config CUTE2TopsSCP64CMLDebugConfig --extract-pe
```

- `--all-dtypes`, `--batch`, `--extended`, and `--extract-pe` are mutually exclusive. Use `CUTE4TopsSCP64CMLDebugConfig` with `--all-dtypes` or `--batch` to test 512-bit operation. The SDK infers the FPE width from the selected configuration; you can omit `--fpe-bytes`.
- `--extended` defines 242 cases, covering bias modes, tiling, large K, transpose, and batch execution. Check the logs for the results of your run.
- GEMM reference data, writeback traces, and UART logs are stored in `cute-sdk/tests/runtime/sv_fpe_datatype_mm/generated/results/`. The extracted vectors are stored in `generated/case1_pe_vectors/` under the same test directory. Replay them with the standalone `run-existing-vectors` target using 256-bit inputs and NVFP4 (opcode 9).

### Standalone Verification

Run these commands from the **cute-fpe repository root**. This workflow requires GNU Make, a C++ compiler, Python 3, and Verilator with `--timing` support.

```bash
make -C rtl_cmodel_compare run RTL_BITSIZE=256 DTYPE=9 VEC_COUNT=100
make -C rtl_cmodel_compare smoke RTL_BITSIZE=512 SMOKE_COUNT=10
```

`run` tests one opcode; `smoke` tests opcodes `0–21` by default. `DTYPE` is an **RTL opcode** and is mapped to a C-model dtype when the numbers differ. Standalone verification does not require a SoC build, CUDA, or a GPU. See the [standalone verification guide](rtl_cmodel_compare/README.md) for the dtype mappings, regression commands, and mismatch replay.

The standalone FPE supports opcodes `0–21`. The current CUTE/SDK GEMM interface uses opcodes `0–19`. Unscaled FP6 opcodes `20/21` can be tested through the standalone flow.
