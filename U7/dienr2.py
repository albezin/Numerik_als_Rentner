import numpy as np
from scipy.linalg import hilbert, invhilbert

def Gauss(A, b):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    n = len(b)
    M = np.column_stack((A, b))
    for i in range(n):
        pivot = i + np.argmax(np.abs(M[i:, i]))
        M[[i, pivot]] = M[[pivot, i]]
        for j in range(i+1, n):
            factor = M[j, i]/M[i, i]
            M[j, i:] =  M[j, i:]-factor*M[i, i:]
    x = np.zeros(n)
    for i in range(n-1, -1, -1):
        x[i] = (M[i, n]-np.dot(M[i, i+1:n], x[i+1:n]))/M[i, i]
    return x


H = hilbert(10)
b = np.ones(10)
H_inv = invhilbert(10)
x_exact = H_inv @ b
x_gauss = Gauss(H, b)
difference = np.linalg.norm(x_exact - x_gauss)
condition = np.linalg.cond(H)
print("Inverse")
print(x_exact)

print("\nGauß")
print(x_gauss)

print("\nNorm:")
print(difference)

print("\nKondi:")
print(condition)
