"""Illustrative check of the order-three example with NumPy and SymPy. The coefficients are provided in the accompanying csv file."""
from pathlib import Path
from math import comb
import numpy as np
from sympy import Poly, symbols

# A row encodes (q0 + q1*s + ... + q4*s**4) / d.
path = Path(__file__).resolve().parent / "entropy_data" / "order_three.csv"
rows = np.loadtxt(path, delimiter=",", skiprows=1, dtype=str)
q = {name: np.array(p, float) / float(d) for name, d, *p in rows}
c = np.array([q[f"c{i}"] for i in range(1, 27)])
B = np.zeros((5, 7, 7))  # B(s) = sum_j s^j B[j]
for i, j in zip(*np.triu_indices(7)):
    B[:, i, j] = B[:, j, i] = q[f"B{i+1}{j+1}"]

s, *xi = symbols("s x1:8")
x, y, z, w = xi[:4]
n, a = 2.5 + s/5, 5 + s/2
tol = 1e-10

def V(k, m):  # monomials of weight k in xi_1,...,xi_m
    if m == 1:
        return [x**k]
    return [xi[m-1]**i * p for i in range(k//m + 1) for p in V(k-i*m, m-1)]

def D(b, P):
    return b*x*P + sum((v-x*u)*P.diff(u) for u, v in zip(xi, xi[1:]))

def A(t):
    return np.array([[11/40+3*t/10, (1-t)/2, 5/12], [(1-t)/2, 5, 9/8], [5/12, 9/8, 1]])

# Compute the production from the fluxes, then compare polynomial coefficients.
F = z**2 + 0.4*x**6 + 11*x**2*y**2 + 17/6*x**3*z + 9/4*x*y*z
R = 0.6*x**5 - 2*x**3*y
S = V(9, 6) @ c @ [1, s, s**2, s**3, s**4]
T = T0 = w + n*x*z
G = a*F*T0
for u in (x, y, z):
    T = D(n+1, T)
    G += F.diff(u)*(T-u*T0)
v3, v5 = V(3, 3), V(5, 5)
energy = F - x**6/8 + D(a, R) - v3 @ A(s) @ v3
production = G + D(a+n, S) - sum(s**j * (v5 @ B[j] @ v5) for j in range(5))
for label, P in [("Energy", energy), ("Production", production)]:
    error = max(abs(float(c)) for c in Poly(P, s, *xi).coeffs())
    print(f"{label} coefficient error: {error:.2e}")
    assert error < tol

# Affine endpoint tests and the seven degree-six Bernstein matrices.
for t in (0, 1):
    assert (5*(n-1.5)-a).subs(s, t) >= -tol and np.linalg.eigvalsh(A(t))[0] > tol
C = [sum(comb(i, j)/comb(6, j)*B[j] for j in range(5)) for i in range(7)]
eig = np.linalg.eigvalsh(C)
print("Smallest Bernstein eigenvalues:", eig[:, 0])
assert abs(eig[0, 0]) < tol and eig[0, 1] > tol and min(eig[1:, 0]) > tol
print("All floating-point checks passed.")
