"""Job limits for a single, disposable Windows VM process."""

import ctypes
from collections.abc import Iterator
from contextlib import contextmanager
from ctypes import wintypes

HOST_COMMIT_MIB = 1024
HOST_CPU_PERCENT = 25


class BasicLimits(ctypes.Structure):
    _fields_ = [
        ("process_time", ctypes.c_int64),
        ("job_time", ctypes.c_int64),
        ("flags", wintypes.DWORD),
        ("min_working_set", ctypes.c_size_t),
        ("max_working_set", ctypes.c_size_t),
        ("active_processes", wintypes.DWORD),
        ("affinity", ctypes.c_size_t),
        ("priority", wintypes.DWORD),
        ("scheduling_class", wintypes.DWORD),
    ]


class ExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("basic", BasicLimits),
        ("io_counters", ctypes.c_uint64 * 6),
        ("process_memory", ctypes.c_size_t),
        ("job_memory", ctypes.c_size_t),
        ("peak_process", ctypes.c_size_t),
        ("peak_job", ctypes.c_size_t),
    ]


class CpuLimits(ctypes.Structure):
    _fields_ = [("flags", wintypes.DWORD), ("rate", wintypes.DWORD)]


class Job:
    def __init__(self) -> None:
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
        self.kernel.CreateJobObjectW.restype = wintypes.HANDLE
        self.kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        self.kernel.OpenProcess.restype = wintypes.HANDLE
        self.kernel.SetInformationJobObject.argtypes = (
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        )
        self.kernel.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
        self.kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        self.handle = self.kernel.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())

    def limit(self, *, processes: int = 1) -> None:
        limits = ExtendedLimits()
        # Active process, job memory, kill on final handle close.
        limits.basic.flags = 0x0008 | 0x0200 | 0x2000
        limits.basic.active_processes = processes
        limits.job_memory = HOST_COMMIT_MIB << 20
        cpu = CpuLimits(0x1 | 0x4, HOST_CPU_PERCENT * 100)
        for kind, value in ((9, limits), (15, cpu)):
            if not self.kernel.SetInformationJobObject(
                self.handle, kind, ctypes.byref(value), ctypes.sizeof(value)
            ):
                raise ctypes.WinError(ctypes.get_last_error())

    def attach(self, pid: int) -> None:
        # PROCESS_SET_QUOTA | PROCESS_TERMINATE
        process = self.kernel.OpenProcess(0x0101, False, pid)
        if not process:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            if not self.kernel.AssignProcessToJobObject(self.handle, process):
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            self.kernel.CloseHandle(process)

    def close(self) -> None:
        self.kernel.CloseHandle(self.handle)


@contextmanager
def limited_job(*, processes: int = 1) -> Iterator[Job]:
    job = Job()
    try:
        job.limit(processes=processes)
        yield job
    finally:
        job.close()
