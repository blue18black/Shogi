"""Windows の省電力の扱い（EcoQoS）を外す。

Windows 11 は、ウィンドウを持たない裏のプロセスを「急がない作業」とみなし、
省電力のコア（E コア）で遅く動かすことがある。学習を裏で動かすと、自己対局が倍近く遅くなった。
プロセスごとに「省電力の扱いをしない」と指定すれば、速いコアも使われる。
"""
from __future__ import annotations

import ctypes
import os
import sys

PROCESS_SET_INFORMATION = 0x0200
PROCESS_POWER_THROTTLING = 4  # PROCESS_INFORMATION_CLASS の ProcessPowerThrottling
PROCESS_POWER_THROTTLING_CURRENT_VERSION = 1
PROCESS_POWER_THROTTLING_EXECUTION_SPEED = 0x1


class _PowerThrottlingState(ctypes.Structure):
    _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]


def disable_power_throttling(pid: int | None = None) -> bool:
    """pid のプロセス（省略時は自分）の省電力の扱いを外す。Windows 以外や失敗したときは False。"""
    if sys.platform != "win32":
        return False
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = ctypes.c_void_p
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    own = pid is None or pid == os.getpid()
    h = k32.GetCurrentProcess() if own else k32.OpenProcess(PROCESS_SET_INFORMATION, False, pid)
    if not h:
        return False
    # ControlMask に EXECUTION_SPEED を立て、StateMask を 0 にする = 「速さを落とさない」と明示する
    st = _PowerThrottlingState(PROCESS_POWER_THROTTLING_CURRENT_VERSION, PROCESS_POWER_THROTTLING_EXECUTION_SPEED, 0)
    ok = bool(k32.SetProcessInformation(h, PROCESS_POWER_THROTTLING, ctypes.byref(st), ctypes.sizeof(st)))
    if not own:
        k32.CloseHandle(h)
    return ok


if __name__ == "__main__":  # python -m shogi_ai.power <pid> ...  動いているプロセスに後から設定する
    for a in sys.argv[1:]:
        print(a, disable_power_throttling(int(a)))
