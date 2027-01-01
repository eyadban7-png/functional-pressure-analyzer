"""Asks Windows to let the tool work at full speed."""
import contextlib
import ctypes

THROTTLING, SPEED = 4, 1            # how far Windows may slow a program down, and the part of it about the processor


class _Throttling(ctypes.Structure):
    _fields_ = [('version', ctypes.c_ulong), ('control', ctypes.c_ulong), ('state', ctypes.c_ulong)]


@contextlib.contextmanager
def full_speed():
    """Keeps ArcGIS Pro on the fast cores of the processor while the tool works.

    When other windows cover a program, Windows may move it to the slow cores. San Francisco took almost twice as long then.
    The wish ends with the run. What the user chose for ArcGIS Pro, such as the efficiency mode of the Task Manager, stays,
    and a Windows that does not know the wish goes on as before.
    """
    before = _throttling()
    free = before is not None and not before.control & SPEED
    if free:
        _throttling(before.control | SPEED, before.state & ~SPEED)
    try:
        yield
    finally:
        if free:
            _throttling(before.control, before.state)


def _throttling(control=None, state=0):
    """Sets how far Windows may slow this program down, or reads it when nothing is given. Nothing comes back if that fails."""
    wish = _Throttling(1, control or 0, state)
    try:
        kernel = ctypes.WinDLL('kernel32')
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        call = kernel.GetProcessInformation if control is None else kernel.SetProcessInformation
        call.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
        return wish if call(kernel.GetCurrentProcess(), THROTTLING, ctypes.byref(wish), ctypes.sizeof(wish)) else None
    except (AttributeError, OSError):
        return None
