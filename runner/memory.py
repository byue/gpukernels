import re
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory


def inspect_binary(binary, kernel=None):
    try:
        dump = subprocess.run(
            ["cuobjdump", "--dump-resource-usage", "--dump-sass", str(binary)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except FileNotFoundError as error:
        raise RuntimeError("The memory report requires cuobjdump from the NVIDIA CUDA Toolkit.") from error
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"cuobjdump could not inspect {binary}\n{error.stderr.strip()}") from error

    resources = re.findall(r"(?m)^[ \t]*Function (\S+):\n[ \t]+REG:(\d+)\b", dump)
    if kernel is not None:
        # nvcc uses Itanium names for the top-level CUDA kernels in this repository.
        prefix = f"_Z{len(kernel)}{kernel}"
        resources = [(symbol, regs) for symbol, regs in resources if symbol == kernel or symbol.startswith(prefix)]
    if len(resources) != 1:
        raise RuntimeError(f"Expected one compiled kernel for the memory report in {binary}.")
    symbol, registers = resources[0]

    sections = re.split(r"(?m)^[ \t]*Function[ \t]*:[ \t]*(\S+)[ \t]*$", dump)
    for function, instructions in zip(sections[1::2], sections[2::2]):
        if function == symbol:
            opcodes = re.findall(r"(?m)^\s*/\*[0-9a-fA-F]+\*/\s+(?:@\S+\s+)?([A-Z][A-Z0-9]*)", instructions)
            if opcodes:
                return Counter(opcodes), int(registers)
    raise RuntimeError(f"cuobjdump did not return instructions for {symbol}.")


def global_payload_bytes(inputs, result):
    read_bytes = sum(tensor.numel() * tensor.element_size() for tensor in inputs)
    return read_bytes, result.numel() * result.element_size()


def report_memory(label, kernel, cuda_library, compiled, inputs, result):
    if compiled is None:
        ops, registers = inspect_binary(cuda_library, kernel)
    else:
        with TemporaryDirectory() as directory:
            binary = Path(directory) / "kernel.cubin"
            binary.write_bytes(compiled.asm["cubin"])
            ops, registers = inspect_binary(binary)

    read_bytes, write_bytes = global_payload_bytes(inputs, result)
    print(
        f"{label}: logical global payload {read_bytes:,} B read / {write_bytes:,} B written per launch; "
        f"static loads/stores global {ops['LDG'] + ops['LDGSTS']}/{ops['STG']}, "
        f"shared {ops['LDS'] + ops['LDSM']}/{ops['STS'] + ops['LDGSTS']}, "
        f"local {ops['LDL']}/{ops['STL']}; {registers} registers/thread",
        flush=True,
    )
