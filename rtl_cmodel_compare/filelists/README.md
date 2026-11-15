# RTL Compilation File Lists

The current Verilator flow does not read handwritten file lists from this directory. The [Makefile](../Makefile) collects the `*.sv` files directly under [rtl/fpe/rtl/](../../rtl/fpe/rtl/), lists `defines.sv` separately, and adds the [testbench](../tb/rtl_cmodel_compare_tb.sv). Synchronize the stage sources to the flat compilation directory before building. Compiling both `rtl/pipe*/` and the flat directory would define the same modules twice.

For standalone builds, the Makefile also generates the configuration header, defines `CUTE_FPE_STANDALONE`, and adds the generated header directory and the RTL directory to the include path. To see the compiler command and its file list, run this from the **cute-fpe repository root**:

```bash
make -n -B -C rtl_cmodel_compare sim RTL_BITSIZE=256
```

`-n` prints the commands without executing them. `-B` shows the full build recipe even if the simulator is already up to date. See the [RTL and C-model comparison guide](../README.md) for configuration and test commands.
