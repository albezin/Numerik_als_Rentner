import sys
sys.path.insert(0,"../U1")
import numpy as np
import matplotlib.pyplot as plt
from U1 import hansi as hs
from U1 import Polation as po

def getxstuetz(n):
    tscheb = lambda a, b, n: .5 * ((b - a) * np.cos((2 * np.arange(n, -1, -1) + 1) * np.pi / (2 * n + 2)) + a + b)

    # Generate Chebyshev nodes and sort in ascending order
    x1 = np.sort(tscheb(0, 1, n))  # Chebyshev nodes sorted in ascending order

    # Reorder nodes with alternating smallest and largest elements
    tmp, x2 = list(x1), []

    while len(tmp) > 1:
        vmax, vmin = max(tmp), min(tmp)
        imax, imin = tmp.index(vmax), tmp.index(vmin)

        # Remove the largest and smallest elements
        tmp.pop(imax)
        tmp.pop(imin if imin < imax else imin - 1)

        # Append smallest and largest to x2
        x2.extend([vmin, vmax])

    # Append the remaining element (if any)
    x2.extend(tmp)

    return np.array(x1), np.array(x2)

def LagrangeInterpolation(xstuetz, ystuetz, xeval):
    xstuetz = np.asarray(xstuetz)
    ystuetz = np.asarray(ystuetz)
    xeval = np.asarray(xeval)
    n = len(xstuetz)
    yeval = np.zeros_like(xeval, dtype=float)
    for i in range(n):
        Li = np.ones_like(xeval, dtype=float)
        for j in range(n):
            if i != j:
                Li *= (xeval - xstuetz[j]) / (
                    xstuetz[i] - xstuetz[j]
                )
        yeval += ystuetz[i] * Li
    print(yeval)
    return yeval

def f(x):
    return 1.0 / (1.0 + 100.0 * x**2)

xeval = np.linspace(-1, 1, 2000)
degrees = [40, 50, 130]

for n in degrees:
    x1, x2 = getxstuetz(n)
    for i in [x1,x2]:
        k = np.zeros(i.size)
        for j in range (i.size):
            k[j] = f(i[j])
        koeffs = hs.dividierte_differenzen(i, k)
        y_newton = po.newton(xeval,i, koeffs)
        y_lagrange = LagrangeInterpolation(i, k, xeval)
        err_lagrange = np.max(np.abs(
            LagrangeInterpolation(i, k, i) - k))
        err_newton = np.max(np.abs(
            po.newton(i, k, i) - k))

        print(f"Lagrange-Fehler: {err_lagrange:.6e}")
        print(f"Newton-Fehler:   {err_newton:.6e}")

        plt.figure(figsize=(9, 5))
        plt.plot(xeval, f(xeval), 'k-')
        plt.plot(xeval, y_lagrange, 'r--')
        plt.plot(xeval, y_newton, 'b:')
        plt.plot(i, k, 'ko', markersize=3)
        plt.xlabel('x')
        plt.ylabel('f(x)')
        plt.grid(True)
        plt.legend()
        plt.tight_layout()

plt.show()
