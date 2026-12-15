# Positivity of solutions to the thin-film equation for $n \geq \frac{87}{38}$

This repository contains the verification code and date for the computer-assisted verification steps in the proof of $n$-admissibility for an entropy. The preprint is "Positivity of solutions to the thin-film equation for $n \geq \frac{87}{38}$" by Bastian Hilder and Jonas Jansen. The preprint can be found at [https://arxiv.org/abs/2612.22845](https://arxiv.org/abs/2612.22845).

### Abstract

We consider the thin-film equation $\partial_t h + \partial_x\bigl(h^n\partial_x^3 h\bigr) = 0$ on the torus. We prove that, for mobility exponents $n\geq\tfrac{87}{38}$, solutions to the thin-film equation with positive initial data stay positive for all times. Hence, they are global classical solutions. More precisely, for $\tfrac{87}{38} \leq n \leq \tfrac{7}{2}$, we find suitable higher-order entropies, which control $h^{\alpha/2m}(t) \in C^{0,1-\frac{1}{2m}}(\mathbb{T})$ for some $\alpha \leq (2m-1)\bigl(n-\tfrac{3}{2}\bigr)$. This complements the classical global existence results for $n \geq \frac{7}{2}$. We verify the admissibility of the higher-order entropies using rigorous computer-assisted methods. We conjecture that admissible higher-order entropies exist for $n > \tfrac{9}{4}$ and we prove that this is sharp in that no admissible higher-order entropies exist for $n \leq \tfrac{9}{4}$.

# Organisation

The repository contains three top-level Python scripts:
- "verify_polynomial.py" verifies a given polynomial entropy over an interval of mobilty exponents
- "verify_angular.py" verifies a given angular entropy over an interval of mobility exponents
- "check_order_three.py" non-rigorous floating point check of the illustrative order-three example in Section 3

**Note:** The main verification files "verify_polynomial.py" and "verify_angular.py" are fully independent. Therefore, some methods are contained in both.

In addition, the data of the entropy families as described in the preprint are contained in entropy_data.
Their structure is outlined in "DATA_STRUCTURE.md".

We now discuss the verification code in a bit more detail.

## The polynomial verification

We outline the rough structure of the verification and refer to Section 3.1. The main steps are to
- verify the exponent admissibility
- verify the positive definiteness of the matrices (the paper only requires semidefiniteness)
- verify the matrix equations

The main verification method in "verify_polynomial.py" is "verify_power" which includes all the verification checks in other methods and returns a valid interval. In particula it is the method to build and check the production matrix equation

The positive definiteness of one of the supplied matrix is checked in "unpack_factor", which is called in "checked_gram" which is called in "verify_power".

The exponent admissibility is checked in "check_exponent_cap", which is called directly in "verify_power".

## The angular verification

We outline the rough structure of the angular verification. The main steps are to

- verify the exponent admissibility
- verify the positive semidefiniteness of the matrices on the two angular regions
- verify the matrix equations for coercivity and production

The main verification method in "verify_angular.py" is "verify", which combines the algebraic checks in "build_matrices" with the scalar positivity checks in "verify_job". A successful full verification prints the valid mobility interval $[1874/625, 7/2]$.

In the implementation, the equation checks are split from the positivity checks.
The matrix equations are checked in "build_matrices", which uses "entropy_and_production" to construct the coercivity and production expressions. These are compared with the supplied matrix representations modulo the equation of the angular surface. The production identities are checked at four mobility parameters, which suffices for their cubic dependence on mobility.

The supplied polynomial matrix factorizations are checked in "check_factorization", which is called in "read_matrices" which is called in "build_matrices". The positive semidefiniteness of the matrices then reduces to eighteen scalar assertions. These are checked in "verify_job" by replaying the supplied subdivision trees in "replay", using exact Bernstein coefficients, which are calculated through the bisection tree (i.e. the coefficients of a child are computed from the parents' coefficients). Known zeros are handled by removing a square factor on the concave region and by the local bound in "check_local" on the convex region.

The exponent admissibility is checked directly in "build_matrices" at the left endpoint of the mobility interval, which implies admissibility throughout the interval.

# Running the verification

Use Python 3.10 or later with NumPy installed. GMPY2 is optional and recommended for speed; when available, the angular verifier automatically uses `gmpy2.mpz`. Otherwise it uses Python's arbitrary-precision integers (this takes a while). Both paths use exact arithmetic. No additional compiler or native executable is required.

From this directory, run both verifiers:

```sh
python3 verify_polynomial.py
python3 verify_angular.py --workers 4
```

Run ordinary Python without `-O` or `-OO`. The angular verifier defaults to one worker; `--workers 4` runs the independend scalar positivity checks using the box-decomposition algorithm in parallel. These are 18 in total, 8 of which are computationally expensive due to the tree depth. Therefore, the workload can accomodate up to eight workers effectively. Its `--only` option is diagnostic and does not certify the full angular family.

In both cases, entropy families can be supplied on other data paths.

```sh
python3 verify_angular.py --workers 4 --metrics /tmp/angular-unflattened-run.json
```
