"""Python bridge for NeuroRuntime.

Two independent integration paths are exposed:

* JSON bridge (`request`, `matmul`, `matvec`, `dot`, `axpy`, `scale`): invokes the
  `neuroruntime bridge <json>` CLI and parses the JSON response. Works anywhere the
  built executable is available and doubles as the reference for non-native hosts.
* Native C ABI bridge (`NativeBridge`): loads the shared library produced by
  `blood build --emit cdylib` and calls `nr_version`, `nr_axpy`, `nr_sgemm` and
  `nr_matvec` directly through ctypes.

Build artifacts are discovered from `NEURORUNTIME_BIN` / `NEURORUNTIME_LIB` or the
standard `build/` and repository-root locations.
"""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[2]
ABI_VERSION = 1


def find_executable(explicit: str | os.PathLike[str] | None = None) -> Path:
    if explicit is not None:
        path = Path(explicit)
        if path.is_file():
            return path.resolve()
        raise FileNotFoundError(f"NeuroRuntime executable not found: {path}")
    env = os.environ.get("NEURORUNTIME_BIN")
    candidates = [
        Path(env) if env else None,
        ROOT / "build" / "neuroruntime.exe",
        ROOT / "neuroruntime.exe",
        ROOT / "build" / "neuroruntime",
        ROOT / "neuroruntime",
    ]
    for candidate in candidates:
        if candidate is not None and candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "NeuroRuntime executable not found; build it with "
        "`blood build -o build/neuroruntime.exe` or set NEURORUNTIME_BIN"
    )


def find_library(explicit: str | os.PathLike[str] | None = None) -> Path:
    if explicit is not None:
        path = Path(explicit)
        if path.is_file():
            return path.resolve()
        raise FileNotFoundError(f"NeuroRuntime library not found: {path}")
    env = os.environ.get("NEURORUNTIME_LIB")
    names = (
        ["neuroruntime.dll", "libneuroruntime.so", "libneuroruntime.dylib"]
        if os.name == "nt"
        else ["libneuroruntime.so", "neuroruntime.dll", "libneuroruntime.dylib"]
    )
    candidates: list[Path] = []
    if env:
        candidates.append(Path(env))
    for name in names:
        candidates.append(ROOT / "build" / name)
        candidates.append(ROOT / name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "NeuroRuntime shared library not found; build it with "
        "`blood build --emit cdylib -o build/neuroruntime.dll` or set NEURORUNTIME_LIB"
    )


def _shape_of(values: Sequence[Any]) -> list[int]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        return []
    if len(values) == 0:
        return [0]
    first = values[0]
    if isinstance(first, (list, tuple)):
        inner = _shape_of(first)
        n = len(values)
        for item in values:
            if not isinstance(item, (list, tuple)) or _shape_of(item) != inner:
                raise ValueError("ragged input arrays are not supported")
        return [n] + inner
    return [len(values)]


def _flatten(values: Any) -> list[float]:
    if isinstance(values, (list, tuple)):
        out: list[float] = []
        for item in values:
            out.extend(_flatten(item))
        return out
    return [float(values)]


def _reshape(flat: Sequence[float], shape: Sequence[int]) -> Any:
    if len(shape) == 0:
        return flat[0] if flat else 0.0
    if len(shape) == 1:
        return [float(x) for x in flat[: shape[0]]]
    if shape[0] == 0:
        return []
    stride = 1
    for dim in shape[1:]:
        stride *= dim
    return [
        _reshape(flat[i * stride : (i + 1) * stride], shape[1:])
        for i in range(shape[0])
    ]


def request(
    payload: dict[str, Any], executable: str | os.PathLike[str] | None = None
) -> dict[str, Any]:
    exe = find_executable(executable)
    proc = subprocess.run(
        [str(exe), "bridge", json.dumps(payload, separators=(",", ":"))],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(ROOT),
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"NeuroRuntime bridge exited with {proc.returncode}: {proc.stderr.strip() or proc.stdout.strip()}"
        )
    text = proc.stdout.strip()
    if not text:
        raise RuntimeError(
            f"NeuroRuntime bridge returned no output: {proc.stderr.strip()}"
        )
    return json.loads(text)


def _checked_response(resp: dict[str, Any]) -> dict[str, Any]:
    if not resp.get("ok", False):
        raise RuntimeError(
            f"NeuroRuntime bridge error: {resp.get('error', 'unknown error')}"
        )
    return resp


def _dispatch(
    op: str,
    a: Any,
    b: Any | None = None,
    alpha: float = 0.0,
    executable: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    a_shape = _shape_of(a)
    a_flat = _flatten(a)
    if b is None:
        b_shape: list[int] = []
        b_flat: list[float] = []
    else:
        b_shape = _shape_of(b)
        b_flat = _flatten(b)
    payload = {
        "op": op,
        "a_shape": a_shape,
        "b_shape": b_shape,
        "a": a_flat,
        "b": b_flat,
        "alpha": float(alpha),
    }
    return _checked_response(request(payload, executable=executable))


def matmul(a: Any, b: Any, executable: str | os.PathLike[str] | None = None) -> Any:
    resp = _dispatch("matmul", a, b, executable=executable)
    return _reshape(resp["result"], resp["result_shape"])


def matvec(a: Any, x: Any, executable: str | os.PathLike[str] | None = None) -> Any:
    resp = _dispatch("matvec", a, x, executable=executable)
    return _reshape(resp["result"], resp["result_shape"])


def dot(a: Any, b: Any, executable: str | os.PathLike[str] | None = None) -> float:
    resp = _dispatch("dot", a, b, executable=executable)
    return float(resp["result"][0])


def axpy(
    a: Any, b: Any, alpha: float, executable: str | os.PathLike[str] | None = None
) -> Any:
    resp = _dispatch("axpy", a, b, alpha=alpha, executable=executable)
    return _reshape(resp["result"], resp["result_shape"])


def scale(
    a: Any, alpha: float, executable: str | os.PathLike[str] | None = None
) -> Any:
    resp = _dispatch("scale", a, alpha=alpha, executable=executable)
    return _reshape(resp["result"], resp["result_shape"])


class NativeBridge:
    """ctypes wrapper around the exported C ABI (`nr_*`)."""

    def __init__(self, library: str | os.PathLike[str] | None = None) -> None:
        self.path = find_library(library)
        self.lib = ctypes.CDLL(str(self.path))
        f32p = ctypes.POINTER(ctypes.c_float)
        c_size = ctypes.c_size_t
        c_u64 = ctypes.c_uint64
        self.lib.nr_version.argtypes = []
        self.lib.nr_version.restype = ctypes.c_uint32
        self.lib.nr_axpy.argtypes = [c_u64, ctypes.c_float, f32p, c_size, f32p, c_size]
        self.lib.nr_axpy.restype = ctypes.c_int32
        self.lib.nr_sgemm.argtypes = [
            c_u64,
            c_u64,
            c_u64,
            f32p,
            c_size,
            f32p,
            c_size,
            f32p,
            c_size,
        ]
        self.lib.nr_sgemm.restype = ctypes.c_int32
        self.lib.nr_matvec.argtypes = [
            c_u64,
            c_u64,
            f32p,
            c_size,
            f32p,
            c_size,
            f32p,
            c_size,
        ]
        self.lib.nr_matvec.restype = ctypes.c_int32

    def version(self) -> int:
        return int(self.lib.nr_version())

    @staticmethod
    def _array(values: Sequence[float]) -> ctypes.Array[ctypes.c_float]:
        return (ctypes.c_float * len(values))(*[float(v) for v in values])

    def axpy(self, x: Sequence[float], y: Sequence[float], alpha: float) -> list[float]:
        if len(x) != len(y):
            raise ValueError("axpy requires equal-length vectors")
        n = len(x)
        xs = self._array(x)
        ys = self._array(y)
        status = int(self.lib.nr_axpy(n, alpha, xs, n, ys, n))
        if status != 0:
            raise RuntimeError(f"nr_axpy failed with status {status}")
        return [float(ys[i]) for i in range(n)]

    def sgemm(
        self, a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]
    ) -> list[list[float]]:
        m = len(a)
        k = len(a[0]) if m else 0
        n = len(b[0]) if b else 0
        if (
            len(b) != k
            or any(len(row) != k for row in a)
            or any(len(row) != n for row in b)
        ):
            raise ValueError("sgemm dimension mismatch")
        a_flat = [row[j] for row in a for j in range(k)]
        b_flat = [row[j] for row in b for j in range(n)]
        c_flat = [0.0] * (m * n)
        aa = self._array(a_flat)
        bb = self._array(b_flat)
        cc = (ctypes.c_float * (m * n))()
        status = int(
            self.lib.nr_sgemm(m, n, k, aa, len(a_flat), bb, len(b_flat), cc, m * n)
        )
        if status != 0:
            raise RuntimeError(f"nr_sgemm failed with status {status}")
        c_flat = [float(cc[i]) for i in range(m * n)]
        return [c_flat[i * n : (i + 1) * n] for i in range(m)]

    def matvec(self, a: Sequence[Sequence[float]], x: Sequence[float]) -> list[float]:
        m = len(a)
        n = len(a[0]) if m else 0
        if len(x) != n or any(len(row) != n for row in a):
            raise ValueError("matvec dimension mismatch")
        a_flat = [row[j] for row in a for j in range(n)]
        xs = self._array(x)
        y = (ctypes.c_float * m)()
        status = int(
            self.lib.nr_matvec(m, n, self._array(a_flat), len(a_flat), xs, len(x), y, m)
        )
        if status != 0:
            raise RuntimeError(f"nr_matvec failed with status {status}")
        return [float(y[i]) for i in range(m)]


__all__ = [
    "ABI_VERSION",
    "NativeBridge",
    "ROOT",
    "axpy",
    "dot",
    "find_executable",
    "find_library",
    "matmul",
    "matvec",
    "request",
    "scale",
]
