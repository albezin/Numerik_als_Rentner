import numpy as np

def romberg(f, a, b, start, bisect):
    I0 = []
    I = np.zeros((bisect + 1, bisect + 1))
    h = (b-a)/start
    fa = f(a)
    fb = f(b)
    t = h * (fa + fb)/2
    for i in range(1, start):
        t = t+h*f(a+i*h)
    for k in range(bisect + 1):
        if k > 0:
            h /= 2
            new_points = a+h*np.arange(1, start*(2**k), 2)
            t = t/2+h*sum(f(x) for x in new_points)
        I0.append(t)
        I[k, 0] = t
    for j in range(1, bisect+1):
        for k in range(j, bisect+1):
            I[k, j] = (4**j*I[k, j-1]-I[k-1, j-1])/(4**j-1)

    return I, I0

def f1(x):
    return np.sqrt(1-x**2)

def f2(x):
    return 1/(1+x**2)

if __name__ == '__main__':
    I , I0 = romberg(f1, 0, 1, 4, 9)
    print(4*I[9, 9])
    I, I0 = romberg(f2, 0, 1, 4, 9)
    print(4*I[9, 9])
    print(np.pi)
