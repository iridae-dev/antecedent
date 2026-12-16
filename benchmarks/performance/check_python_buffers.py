"""Differential checks and timings for the isolated python_buffers module."""

from statistics import median
from timeit import repeat

import numpy as np
import python_buffers as b


class Offset(np.ndarray):
    def __getitem__(self, key):
        return super().__getitem__(key) + 1


rng = np.random.default_rng(42)
x = rng.bit_generator.random_raw(65536).view("f8")
x[:8] = [0.0, -0.0, np.inf, -np.inf, np.nan, 5e-324, -5e-324, np.finfo(float).max]
unaligned = np.ndarray(x.shape, dtype="f8", buffer=bytearray(x.nbytes + 1), offset=1)
unaligned[:] = x
small = np.arange(64.0)
for a in [
    x,
    x[::-1],
    x[::3],
    np.broadcast_to(x[1], x.shape),
    x[:0],
    unaligned,
    small.astype(">f8"),
    small.astype("f4"),
    small.astype("i8"),
    small.view(Offset),
    small.tolist(),
    tuple(small),
]:
    expected = b.baseline(a).tobytes()
    assert b.snapshot(a).tobytes() == expected
    cols, optional = b.nested([a], a)
    assert np.asarray(cols[0]).tobytes() == np.asarray(optional).tobytes() == expected
assert b.nested([], None) == ([], None)
for a in [x, x[::-1], x[::2], x.tolist()]:
    for func in (b.baseline, b.snapshot):
        print(
            func.__name__,
            len(a),
            median(repeat(lambda f=func, v=a: f(v), repeat=9, number=3)) * 1e6 / 3,
        )
print("Rust copy (us)", median(b.native(x, 500) for _ in range(9)) * 1e6)
