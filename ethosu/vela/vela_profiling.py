# Copyright 2025-2026 NXP
#
# SPDX-License-Identifier: Apache-2.0
#

import mmap
import os
import sys
import re
import subprocess
import argparse
import platform

from ethosu import regor
from ethosu.vela import architecture_features
from ethosu.vela.vela import get_format


def system_cmd(cmd, cwd="./", shell=True, output=False, exceptionOnError=False, show_cmd=False):
    process = subprocess.Popen(cmd, cwd=cwd, shell=shell, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    cmd_out, cmd_err = process.communicate()
    if output:
        print(":%s$ %s" % (cwd, cmd))
        print(cmd_out.strip().decode("utf-8"))
    else:
        if show_cmd:
            cmd_out = f"# {cmd}\n".encode("utf-8") + cmd_out
    if process.returncode != 0:
        print(cmd_err.strip().decode("utf-8"))
        if exceptionOnError:
            raise Exception('Error running command: "%s"' % cmd)

    try:
        return cmd_out.strip().decode("utf-8"), cmd_err.strip().decode("utf-8"), process.returncode
    except:
        return str(cmd_out.strip()), str(cmd_err.strip()), process.returncode


def vela_convert(input_model, converted_model):
    output_dir = os.path.dirname(converted_model) or "."
    os.makedirs(output_dir, exist_ok=True)

    arch = architecture_features.ArchitectureFeatures(
        vela_config_files=None,
        system_config=architecture_features.ArchitectureFeatures.DEFAULT_CONFIG,
        memory_mode=architecture_features.ArchitectureFeatures.DEFAULT_CONFIG,
        accelerator_config="ethos-u65-256",
        max_blockdep=architecture_features.ArchitectureFeatures.MAX_BLOCKDEP,
        verbose_config=False,
        arena_cache_size=384 * 1024,
    )

    # Build system config string for regor
    system_config = "[architecture]\n"
    system_config += f"macs={arch.num_macs_per_cycle}\n"
    system_config += f"cores={arch.ncores}\n"
    system_config += "[vela]\n"
    system_config += f"system_config_name={arch.system_config}\n"
    system_config += f"memory_mode_name={arch.memory_mode}\n"
    for config_file in arch.vela_config_files:
        with open(config_file, "rb") as f:
            system_config += f.read().decode("utf-8")

    # Build compiler options string
    options = "[compiler]\noutput_format=TFLite\n"
    options += "\n[scheduler]\noptimize=Speed\n"
    options += f"arena_size_limit={arch.arena_cache_size}\n"

    # Read and compile using mmap (get_format requires mmap)
    with open(input_model, "rb") as f:
        with mmap.mmap(f.fileno(), length=0, access=mmap.ACCESS_READ) as network:
            fmt = get_format(network)
            compiled_model = regor.compile("EthosU65", network, fmt, system_config, options=options)

    # Write compiled tflite
    assert isinstance(compiled_model, regor.CompiledTFLiteModel)
    with open(converted_model, "wb") as f:
        f.write(compiled_model.model)

    return compiled_model


def get_counter(converted_model, delegate_path, pmu_events):
    pmus = [0, 0, 0, 0]
    cycle = 1

    delegate_option = "enable_cycle_counter:true;"
    for idx, pmu in enumerate(pmu_events):
        delegate_option += f"pmu_event{idx}:{pmu};"

    out, err, ret = system_cmd(
        f"/usr/bin/tensorflow-lite*/examples/benchmark_model "
        f"--graph={converted_model} "
        f"--external_delegate_path={delegate_path} "
        f'--external_delegate_options="{delegate_option}" '
        f"--max_secs=0.001"
    )

    pattern = r".*Ethos_u\s*PMUs\s*:\s*\[ ([0-9]+) ([0-9]+) ([0-9]+) ([0-9]+) \].*"
    m = re.search(pattern, out)
    if m:
        pmus = [int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))]
    else:
        print("WARN: pmu count is not captured")

    pattern = r".*Ethos-u\s*cycle\s*counter:\s*([0-9]+).*"
    m = re.search(pattern, out)
    if m:
        cycle = int(m.group(1))
    else:
        print("WARN: cycle count is not captured")

    return cycle, pmus


# Ethos-U65 High-End: SRAM (16 GB/s) and DRAM (3.75 GB/s)
SRAM_BPC = 16.0
DRAM_BPC = 3.75


def main():
    machine = platform.machine().lower()
    if "aarch64" not in machine:
        print("warn: running on imx93 board, please.")
        sys.exit(1)

    argv = sys.argv[1:]

    parser = argparse.ArgumentParser(
        prog="vela-prof", description="Runtime model profiling tool for vela model on the i.MX93 platform."
    )
    parser.add_argument("-i", "--input", required=True, help="Input tflite model")
    parser.add_argument(
        "-e",
        "--delegate",
        required=False,
        default="libethosu_delegate.so",
        help="External delegate library (default: %(default)s)",
    )

    args = parser.parse_args(argv)

    if not os.path.exists(args.input):
        print(f"Error: No such file: {args.input}")
        sys.exit(1)

    dir_name, file_name = os.path.split(args.input)
    basename = os.path.splitext(file_name)[0]
    converted_model = os.path.join(dir_name, basename + "_vela.tflite")

    # Convert model
    compiled_model = vela_convert(args.input, converted_model)

    print(f"Info: Profiling model {converted_model} with PMU:")
    print("================================================")

    cycle, pmus = get_counter(converted_model, args.delegate, [62, 67, 40, 45])

    mac_count = compiled_model.perf_report.macCount
    if mac_count:
        print(f"NPU Utilization: {mac_count * 100 / 256 / cycle:.1f}% = {mac_count} / 256 / {cycle} ")
        print("")

    rd, wr = pmus[0], pmus[1]
    print(f"DRAM Utilization: {(rd + wr) * 1600 / cycle / DRAM_BPC:.1f}% = {(rd + wr)} * 16 / {cycle} / {DRAM_BPC}")
    print(f"   read : {rd * 1600 / cycle / DRAM_BPC:.1f}% = {rd} * 16 / {cycle} / {DRAM_BPC}")
    print(f"   write: {wr * 1600 / cycle / DRAM_BPC:.1f}% = {wr} * 16 / {cycle} / {DRAM_BPC}")
    print("")

    rd, wr = pmus[2], pmus[3]
    print(f"SRAM Utilization: {(rd + wr) * 1600 / cycle / SRAM_BPC:.1f}% = {(rd + wr)} * 16 / {cycle} / {SRAM_BPC}")
    print(f"   read : {rd * 1600 / cycle / SRAM_BPC:.1f}% = {rd} * 16 / {cycle} / {SRAM_BPC}")
    print(f"   write: {wr * 1600 / cycle / SRAM_BPC:.1f}% = {wr} * 16 / {cycle} / {SRAM_BPC}")


if __name__ == "__main__":
    main()
