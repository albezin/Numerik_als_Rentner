import numpy as np
import matplotlib.pyplot as plt

def diffquotforward(f,x0,h):
    return (f(x0+h)-f(x0))/h
def diffquotbackward(f,x0,h):
    return (f(x0)-f(x0-h))/h
def diffquotcentral(f,x0,h):
    return (f(x0+h)-f(x0-h))/(2*h)

f = np.sin
df_exact = np.cos
x0 = 2
k = np.arange(1, 61)
h = 1/2**k
exact = df_exact(x0)

def calculate_errors(dtype):
    h_dtype = np.asarray(h, dtype=dtype)
    x_dtype = dtype(x0)
    def f_dtype(x):
        return np.sin(dtype(x))
    forward = np.array([
        diffquotforward(f_dtype, x_dtype, hi)
        for hi in h_dtype
    ])
    backward = np.array([
        diffquotbackward(f_dtype, x_dtype, hi)
        for hi in h_dtype
    ])
    central = np.array([
        diffquotcentral(f_dtype, x_dtype, hi)
        for hi in h_dtype
    ])
    exact_dtype = np.cos(x_dtype)
    err_forward = np.abs(forward - exact_dtype)
    err_backward = np.abs(backward - exact_dtype)
    err_central = np.abs(central - exact_dtype)

    return err_forward, err_backward, err_central

errors_double = calculate_errors(np.double)
errors_single = calculate_errors(np.single)
plt.figure(figsize=(9, 6))

plt.loglog(h, errors_double[0], 'r-', label='Vorwärts')
plt.loglog(h, errors_double[1], 'b-', label='Rückwärts')
plt.loglog(h, errors_double[2], 'g-', label='Zentral')

plt.xlabel('h')
plt.ylabel('Absolut')
plt.grid(True, which='both')
plt.legend()
plt.tight_layout()

plt.figure(figsize=(9, 6))
plt.loglog(h, errors_single[0], 'r-', label='Vorwärts')
plt.loglog(h, errors_single[1], 'b-', label='Rückwärts')
plt.loglog(h, errors_single[2], 'g-', label='Zentral')
plt.xlabel('h')
plt.ylabel('Absolut')
plt.grid(True, which='both')
plt.legend()
plt.tight_layout()

plt.show()
