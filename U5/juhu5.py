import numpy as np
import matplotlib.pyplot as plt

def AdaptiveQuadratur(f, a, b, epsilon, hmax, hmin):
    x = [a]
    I = 0.0
    h = hmax
    xi = a

    while xi < b:
        hi = min(h, b - xi)
        fa = f(xi)
        fb = f(xi + hi)
        fm = f(xi + hi / 2)
        M = hi * fm
        T = hi * (fa + fb) / 2
        error = (2 / 3) * abs(M - T)
        tolerance = epsilon * hi / (b - a)
        if error <= tolerance:
            I += T
            xi += hi
            x.append(xi)
            h = min(2 * h, hmax)
        else:
            h = h / 2
            if h < hmin:
                raise ValueError(
                    "KEK"
                )

    return I, np.array(x)

def f1(x):
    return 1 / (0.01 + x**2)


def f2(x):
    return 4 * np.sqrt(1 - x**2)


def f3(x):
    return -100 * x**2 * (x**2 - 0.25)

epsilon = 1e-6
hmin = 1e-15
hmax = 1.0

functions = [
    (f1, 0, 5, "I1"),
    (f2, 0, 1, "I2"),
    (f3, -0.5, 0.5, "I3")
]
results = []
for f, a, b, name in functions:
    I, x = AdaptiveQuadratur(
        f, a, b, epsilon, hmax, hmin
    )
    x_eq = np.linspace(a, b, len(x))
    I_eq = np.trapezoid(f(x_eq), x_eq)
    results.append((f, x, a, b, name))

    print("-----------------------------------")
    print(name)
    print("-----------------------------------")
    print("Adaptives Integral:", I)
    print("Stützstellen:", len(x))
    print("Äquidistantes Integral:", I_eq)
    print()

fig, axes = plt.subplots(3, 1, figsize=(10, 12))
for ax, (f, x, a, b, name) in zip(axes, results):
    h = np.diff(x)
    x_mid = (x[:-1] + x[1:]) / 2
    ax.plot(x_mid, np.log10(h), 'b.-')
    ax.set_title(name)
    ax.set_xlabel("x")
    ax.set_ylabel("log10(h)")
    ax.grid(True)

plt.tight_layout()
plt.show()
