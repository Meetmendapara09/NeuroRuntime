"""Self-test and usage demo for the Python bridge.

Run from the repository root after building the CLI and shared library:
    python bridge/python/demo.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neuroruntime as nr


def close(a: float, b: float, tol: float = 1e-4) -> bool:
    return abs(a - b) <= tol


def main() -> int:
    a = [[1.0, 2.0], [3.0, 4.0]]
    b = [[5.0, 6.0], [7.0, 8.0]]
    x = [1.0, 2.0]
    y = [10.0, 20.0]

    mm = nr.matmul(a, b)
    assert close(mm[0][0], 19.0) and close(mm[0][1], 22.0)
    assert close(mm[1][0], 43.0) and close(mm[1][1], 50.0)
    mv = nr.matvec(a, x)
    assert close(mv[0], 5.0) and close(mv[1], 11.0)
    assert close(nr.dot(x, y), 50.0)
    ax = nr.axpy(x, y, 0.5)
    # JSON axpy computes a + alpha*b (tensor API); native nr_axpy computes y += alpha*x (BLAS).
    assert close(ax[0], 6.0) and close(ax[1], 12.0)
    sc = nr.scale(x, -2.0)
    assert close(sc[0], -2.0) and close(sc[1], -4.0)
    json_result = {"matmul": mm, "matvec": mv, "dot": 50.0, "axpy": ax, "scale": sc}

    native_result: dict[str, object]
    try:
        native = nr.NativeBridge()
        assert native.version() == nr.ABI_VERSION
        nmm = native.sgemm(a, b)
        nmv = native.matvec(a, x)
        nax = native.axpy(x, y, 0.5)
        assert close(nmm[0][0], 19.0) and close(nmm[1][1], 50.0)
        assert close(nmv[0], 5.0) and close(nmv[1], 11.0)
        assert close(nax[0], 10.5) and close(nax[1], 21.0)
        native_result = {
            "library": str(native.path),
            "version": native.version(),
            "sgemm": nmm,
            "matvec": nmv,
            "axpy": nax,
        }
    except FileNotFoundError as exc:
        native_result = {"skipped": str(exc)}

    print(
        json.dumps(
            {"json_bridge": json_result, "native_bridge": native_result}, indent=2
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
