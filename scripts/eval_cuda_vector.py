"""JIT a bounded FP32 addition kernel and compare it with cuBLAS SAXPY on Windows."""

import argparse
import ctypes as c
import hashlib
import json
import os
from array import array
from collections.abc import Callable
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from statistics import median
from typing import Any

PTX = b""".version 8.0
.target sm_80
.address_size 64
.visible .entry add_vectors(.param .u64 x, .param .u64 y, .param .u32 n) {
    .reg .pred %outside;
    .reg .u32 %block, %size, %thread, %index, %n;
    .reg .u64 %x, %y, %offset;
    .reg .f32 %left, %right, %sum;
    mov.u32 %block, %ctaid.x;
    mov.u32 %size, %ntid.x;
    mov.u32 %thread, %tid.x;
    mad.lo.u32 %index, %block, %size, %thread;
    ld.param.u32 %n, [n];
    setp.ge.u32 %outside, %index, %n;
    @%outside bra DONE;
    mul.wide.u32 %offset, %index, 4;
    ld.param.u64 %x, [x];
    ld.param.u64 %y, [y];
    add.u64 %x, %x, %offset;
    add.u64 %y, %y, %offset;
    ld.global.f32 %left, [%x];
    ld.global.f32 %right, [%y];
    add.rn.f32 %sum, %left, %right;
    st.global.f32 [%y], %sum;
DONE:
    ret;
}
"""

Pointer = c.c_void_p
Int = c.c_int
UInt = c.c_uint
SAMPLES = 7
LAUNCHES = 20


def api(library: c.CDLL, name: str, *argument_types: Any) -> Callable[..., None]:
    native = getattr(library, name)
    native.argtypes = argument_types
    native.restype = Int

    def call(*args: Any) -> None:
        status = native(*args)
        if status:
            raise RuntimeError(f"{name} returned CUDA status {status}.")

    return call


def measure(toolkit: Path) -> dict[str, Any]:
    with ExitStack() as stack:
        stack.enter_context(os.add_dll_directory(str(toolkit)))
        runtime = c.CDLL(str(toolkit / "cudart64_13.dll"))
        blas = c.CDLL(str(toolkit / "cublas64_13.dll"))
        driver = c.WinDLL("nvcuda.dll")
        api(driver, "cuInit", UInt)(0)
        api(runtime, "cudaSetDevice", Int)(0)
        free = api(runtime, "cudaFree", Pointer)
        free(None)
        device = c.create_string_buffer(128)
        api(driver, "cuDeviceGetName", Pointer, Int, Int)(device, len(device), 0)
        version = Int()
        api(driver, "cuDriverGetVersion", c.POINTER(Int))(c.byref(version))
        module, kernel, handle = Pointer(), Pointer(), Pointer()
        api(driver, "cuModuleLoadData", c.POINTER(Pointer), c.c_char_p)(c.byref(module), PTX)
        stack.callback(api(driver, "cuModuleUnload", Pointer), module)
        api(driver, "cuModuleGetFunction", c.POINTER(Pointer), Pointer, c.c_char_p)(
            c.byref(kernel), module, b"add_vectors"
        )
        api(blas, "cublasCreate_v2", c.POINTER(Pointer))(c.byref(handle))
        stack.callback(api(blas, "cublasDestroy_v2", Pointer), handle)
        saxpy = api(
            blas, "cublasSaxpy_v2", Pointer, Int, c.POINTER(c.c_float), Pointer, Int, Pointer, Int
        )
        launch = api(
            driver,
            "cuLaunchKernel",
            Pointer,
            UInt,
            UInt,
            UInt,
            UInt,
            UInt,
            UInt,
            UInt,
            Pointer,
            c.POINTER(Pointer),
            Pointer,
        )
        malloc = api(runtime, "cudaMalloc", c.POINTER(Pointer), c.c_size_t)
        memcpy = api(runtime, "cudaMemcpy", Pointer, Pointer, c.c_size_t, Int)
        create = api(runtime, "cudaEventCreate", c.POINTER(Pointer))
        destroy = api(runtime, "cudaEventDestroy", Pointer)
        record = api(runtime, "cudaEventRecord", Pointer, Pointer)
        wait = api(runtime, "cudaEventSynchronize", Pointer)
        elapsed = api(runtime, "cudaEventElapsedTime", c.POINTER(c.c_float), Pointer, Pointer)
        start, end = Pointer(), Pointer()
        for event in (start, end):
            create(c.byref(event))
            stack.callback(destroy, event)

        rows = []
        for count in (131_071, 1_048_576, 4_194_305):
            x = array("f", ((i % 97 - 48) / 8 for i in range(count)))
            y = array("f", ((i % 61 - 30) / 16 for i in range(count)))
            actual = array("f", [0]) * count
            floats = c.c_float * count
            host_x, host_y, host_actual = (floats.from_buffer(item) for item in (x, y, actual))
            byte_count = count * x.itemsize
            with ExitStack() as allocations:
                dx, dy = Pointer(), Pointer()
                for pointer in (dx, dy):
                    malloc(c.byref(pointer), byte_count)
                    allocations.callback(free, pointer)
                memcpy(dx, host_x, byte_count, 1)
                size = UInt(count)
                params = (Pointer * 3)(c.addressof(dx), c.addressof(dy), c.addressof(size))
                alpha = c.c_float(1.0)

                candidate = partial(
                    launch, kernel, (count + 255) // 256, 1, 1, 256, 1, 1, 0, None, params, None
                )
                baseline = partial(saxpy, handle, count, c.byref(alpha), dx, 1, dy, 1)

                timings: dict[str, list[float]] = {"cublas_saxpy": [], "ptx_add": []}
                variants = (("cublas_saxpy", baseline), ("ptx_add", candidate))
                for name, invoke in variants:
                    memcpy(dy, host_y, byte_count, 1)
                    invoke()
                    memcpy(host_actual, dy, byte_count, 2)
                    if any(z != a + b for a, b, z in zip(x, y, actual, strict=True)):
                        raise ValueError(
                            f"{name} disagrees with the CPU reference for {count} items."
                        )
                for sample in range(SAMPLES):
                    for name, invoke in variants[:: 1 if sample % 2 == 0 else -1]:
                        memcpy(dy, host_y, byte_count, 1)
                        record(start, None)
                        for _ in range(LAUNCHES):
                            invoke()
                        record(end, None)
                        wait(end)
                        milliseconds = c.c_float()
                        elapsed(c.byref(milliseconds), start, end)
                        timings[name].append(milliseconds.value / LAUNCHES)
                rows.append({"elements": count, "verified": True, "samples_ms": timings})
        return {"gpu": device.value.decode(), "driver_api_version": version.value, "trials": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--toolkit", type=Path, required=True, help="Trusted CUDA 13 DLL directory."
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("This experiment uses the installed Windows CUDA driver.")
    if args.output.exists():
        parser.error("Choose a new result file.")
    report = measure(args.toolkit.resolve(strict=True))
    report["ptx_sha256"] = hashlib.sha256(PTX).hexdigest()
    report["launches_per_sample"] = LAUNCHES
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for row in report["trials"]:
        medians = {name: round(median(times), 6) for name, times in row["samples_ms"].items()}
        print(row["elements"], medians)


if __name__ == "__main__":
    main()
