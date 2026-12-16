import time
import numpy as np
from typing import Tuple
import scipy.linalg
import matplotlib.pyplot as plt

def split_LR(LR: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    L = np.tril(LR, -1) + np.eye(LR.shape[0], dtype=LR.dtype)
    R = np.triu(LR)
    return L, R

def LRnaive(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = A.shape[0]
    for k in range(n - 1):
        for i in range(k + 1, n):
            A[i, k] /= A[k, k]
            for j in range(k + 1, n):
                A[i, j] -= A[i, k] * A[k, j]
    return split_LR(A)

def LRpivot(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = A.shape[0]
    p = np.arange(n)
    for k in range(n):
        piv = k
        for i in range(k + 1, n):
            if abs(A[p[i], k]) > abs(A[p[piv], k]):
                piv = i
        p[k], p[piv] = p[piv], p[k]
        for i in range(k + 1, n):
            A[p[i], k] /= A[p[k], k]
            for j in range(k + 1, n):
                A[p[i], j] -= A[p[i], k] * A[p[k], j]
    L, R = split_LR(A[p])
    return p, L, R

def LRnaive2(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = A.shape[0]
    for k in range(n - 1):
        A[k + 1:, k] /= A[k, k]
        A[k + 1:, k + 1:] -= np.outer(A[k + 1:, k], A[k, k + 1:])
    return split_LR(A)

def LRpivot2(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = A.shape[0]
    p = np.arange(n)
    for k in range(n):
        piv = k + np.argmax(np.abs(A[p[k:], k]))
        p[[k, piv]] = p[[piv, k]]
        rows = p[k + 1:]
        A[rows, k] /= A[p[k], k]
        A[rows, k + 1:] -= np.outer(A[rows, k], A[p[k], k + 1:])
    L, R = split_LR(A[p])
    return p, L, R

def test() -> None:
    rng = np.random.default_rng(42)
    for n in [1, 2, 5, 50, 100]:
        A = rng.random((n, n)) + n * np.eye(n)
        _, L_s, R_s = scipy.linalg.lu(A)
        for f in (LRnaive, LRnaive2):
            L, R = f(A.copy())
            assert np.allclose(L, L_s) and np.allclose(R, R_s)
            assert np.allclose(L @ R, A)

        A = rng.standard_normal((n, n))
        P_s, L_s, R_s = scipy.linalg.lu(A)
        for f in (LRpivot, LRpivot2):
            p, L, R = f(A.copy())
            assert np.array_equal(np.eye(n)[p], P_s.T)
            assert np.allclose(L, L_s) and np.allclose(R, R_s)
            assert np.allclose(L @ R, A[p])
    print("jippie")


def measure(f, A: np.ndarray) -> float:
    B = A.copy()
    t0 = time.perf_counter()
    f(B)
    return time.perf_counter() - t0

def compare() -> None:
    sizes = [50, 100, 200, 300, 500]
    routines = [LRnaive, LRpivot, LRnaive2, LRpivot2]
    times = {f.__name__: [] for f in routines}

    rng = np.random.default_rng(0)
    for n in sizes:
        A = rng.random((n, n))
        for f in routines:
            times[f.__name__].append(measure(f, A))

    print(f"{'n':>5}" + "".join(f"{name:>12}" for name in times))
    for i, n in enumerate(sizes):
        print(f"{n:>5}" + "".join(f"{t[i]:>11.4f}s" for t in times.values()))

    for (name, t), marker in zip(times.items(), "os^D"):
        plt.loglog(sizes, t, marker=marker, label=name)
    plt.xlabel("Matrixgröße n")
    plt.ylabel("Zeit [s]")
    plt.title("Laufzeit")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig("laufzeiten.png", dpi=150)
    plt.show()

def example() -> None:
    A = np.array([[0.0, 2.0, 1.0],
                  [1.0, 1.0, 1.0],
                  [2.0, 1.0, 0.0]])
    print("det(A) =", np.linalg.det(A))

    for f in (LRnaive, LRnaive2):
        with np.errstate(divide="ignore", invalid="ignore"):
            L, R = f(A.copy())
        print(f"\n{f.__name__}:\nL =\n{L}\nR =\n{R}")

    for f in (LRpivot, LRpivot2):
        p, L, R = f(A.copy())
        print(f"\n{f.__name__}:\np = {p}\nL =\n{L}\nR =\n{R}")
        print("PA == LR:", np.allclose(A[p], L @ R))

if __name__ == "__main__":
    test()
    example()
    compare()