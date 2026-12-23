"""ctypes access to the compiled core."""
import ctypes as C, os, pathlib, subprocess
import numpy as np
_H = pathlib.Path(__file__).resolve().parent
_so = _H / "libcore.so"
if not _so.exists():
    subprocess.check_call(["gcc", "-O3", "-march=native", "-ffast-math", "-fno-finite-math-only", "-shared", "-fPIC",
                           "-o", str(_so), str(_H.parent / "csrc" / "core.c"), "-lm"])
lib = C.CDLL(str(_so))
D = np.ctypeslib.ndpointer(np.float64, flags="C"); I = np.ctypeslib.ndpointer(np.int32, flags="C")
U8 = np.ctypeslib.ndpointer(np.uint8, flags="C")
lib.fm_kernel.argtypes = [C.c_double, C.c_long, D]
lib.fm_encode.argtypes = [D, D, C.c_long, C.c_int, C.c_int, I]; lib.fm_encode.restype = C.c_long
lib.fm_memory.argtypes = [I, C.c_long, C.c_int, D, C.c_int, C.c_long, D]
lib.fm_transitions.argtypes = [I, C.c_long, C.c_int, D, C.c_int, C.c_long, I, C.c_int, D]
lib.fm_returns.argtypes = [I, C.c_long, C.c_int, D, C.c_int, C.c_long, D, D, D, D]
lib.fm_block_mse.argtypes = [U8, C.c_long, D, C.c_long, C.c_double, C.POINTER(C.c_double), C.POINTER(C.c_long)]
