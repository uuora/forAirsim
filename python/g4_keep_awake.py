"""Make a temporary Windows idle-sleep request only while a named local job runs."""
import argparse
from contextlib import contextmanager
import ctypes as ct
from ctypes import wintypes as win
import os
import subprocess
import sys
from time import monotonic


@contextmanager
def active_job():
    if os.name != "nt":
        raise OSError("This helper requires Windows")
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    request = kernel.SetThreadExecutionState
    request.argtypes = [win.DWORD]
    request.restype = win.DWORD
    continuous, system = 0x80000000, 0x00000001
    if not request(continuous | system):
        raise ct.WinError(ct.get_last_error())
    try:
        print("Holding an idle sleep request during the batch. Display settings unchanged.", flush=True)
        yield kernel
    finally:
        if not request(continuous):
            raise ct.WinError(ct.get_last_error())
        print("Released the temporary sleep request.", flush=True)


def follow(kernel, pid, seconds):
    kernel.OpenProcess.argtypes = [win.DWORD, win.BOOL, win.DWORD]
    kernel.OpenProcess.restype = win.HANDLE
    kernel.WaitForSingleObject.argtypes = [win.HANDLE, win.DWORD]
    kernel.WaitForSingleObject.restype = win.DWORD
    kernel.CloseHandle.argtypes = [win.HANDLE]
    kernel.CloseHandle.restype = win.BOOL
    handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE only
    if not handle:
        raise ct.WinError(ct.get_last_error())
    try:
        end = monotonic()+seconds
        while monotonic()<end:
            result = kernel.WaitForSingleObject(handle, 1000)
            if result == 0:
                return
            if result != 0x102:
                raise ct.WinError(ct.get_last_error())
        raise TimeoutError("Sleep request expired. The monitored job was left running.")
    finally:
        kernel.CloseHandle(handle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int)
    parser.add_argument("--max-seconds", type=int, default=14400)
    parser.add_argument("script", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if bool(args.pid) == bool(args.script) or args.max_seconds < 1:
        parser.error("Specify either an existing process ID or a Python script and its arguments")
    with active_job() as kernel:
        if args.pid:
            follow(kernel, args.pid, args.max_seconds)
        else:
            return subprocess.call([sys.executable, "-B", "-u", *args.script])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
