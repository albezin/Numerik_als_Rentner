
import numpy as np
import matplotlib.pyplot as pl

def Extrapolate(f, h, n, order):
    H = np.array([h(i) for i in range(1, n+1)])
    A = np.array([H**(order*j) for j in range(n)]).T
    b = np.zeros(n)
    b[0] = 1
    weights = np.linalg.solve(A.T, b)
    values = np.array([f(H[i]) for i in range(n)])
    return np.dot(weights, values)

exact = np.cos(2)
def forward(h):
    return (np.sin(2+h) - np.sin(2)) / h
def central(h):
    return (np.sin(2+h) - np.sin(2-h)) / (2*h)
def h_bulirsch(i):
    n = [1, 2, 3, 4]
    while len(n) < i:
        n.append(2*n[-2])
    return 0.5 / n[i-1]
def h_halving(i):
    return 0.5 * 0.5**(i-1)
def calculate(h_function, order):
    errors_extrap = []
    errors_simple = []
    hs = []

    for n in range(1, 61):
        hs.append(h_function(n))
        approx = Extrapolate(
            forward if order == 1 else central,
            h_function,
            n,
            order
        )
        errors_extrap.append(abs(approx - exact))
        simple = (
            forward(h_function(n))
            if order == 1
            else central(h_function(n))
        )
        errors_simple.append(abs(simple - exact))
    return hs, errors_extrap, errors_simple
for name, h_function in [
    ("bul", h_bulirsch),
    ("halb", h_halving)
]:

    for order, method in [
        (1, "V"),
        (2, "Z")
    ]:

        hs, err_ext, err_simple = calculate(
            h_function, order
        )

        plt.figure(figsize=(9, 5))

        plt.loglog(
            hs, err_ext,
            label="extrapol"
        )

        plt.loglog(
            hs, err_simple,
            label="nichtextrapol"
        )

        plt.xlabel("h(n)")
        plt.ylabel("fehler")
        plt.title(f"{method} - {name}")
        plt.grid(True, which="both")
        plt.legend()
        plt.gca().invert_xaxis()
        plt.show()