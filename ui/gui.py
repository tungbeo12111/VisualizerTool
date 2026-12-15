"""GUI Entrypoint with Windows JobObject lifecycle & mandatory resource gatekeeper."""
from __future__ import annotations

import multiprocessing
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_PROCESS_JOB_HANDLE = None
_SINGLE_INSTANCE_HANDLE = None


def _bind_windows_job_object() -> None:
    """Tie child FFmpeg/worker processes to GUI process lifetime on Windows."""
    global _PROCESS_JOB_HANDLE
    if os.name != "nt" or _PROCESS_JOB_HANDLE is not None:
        return
    try:
        import ctypes
        from ctypes import wintypes

        class BasicLimits(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_longlong),
                ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class ExtendedLimits(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", BasicLimits),
                ("IoInfo", ctypes.c_ulonglong * 6),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = k32.CreateJobObjectW(None, None)
        if not handle:
            return
        limits = ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if k32.SetInformationJobObject(handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            k32.AssignProcessToJobObject(handle, k32.GetCurrentProcess())
            _PROCESS_JOB_HANDLE = handle
    except Exception:
        pass


def main() -> int:
    multiprocessing.freeze_support()
    _bind_windows_job_object()

    from PySide6.QtWidgets import QApplication

    from app.services.resource_catalog import missing_core_resources
    from ui.main_window import VisualizerMainWindow
    from ui.views.device_resource_dialog import DeviceResourceDialog

    app = QApplication(sys.argv)
    app.setApplicationName("Music Visualizer Studio")

    if missing_core_resources():
        gate = DeviceResourceDialog(mandatory_gate=True)
        if gate.exec() != DeviceResourceDialog.Accepted or missing_core_resources():
            return 0

    win = VisualizerMainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
