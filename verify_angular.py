#!/usr/bin/env python3
# Verify the angular family using its original scalar polynomials.

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
from functools import cache
from math import comb, lcm, prod
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import sys
import time

import numpy as np

try:
    from gmpy2 import mpz as Integer
    INTEGER_BACKEND = 'gmpy2.mpz'
except ImportError:
    Integer = int
    INTEGER_BACKEND = 'python.int'
    print("gmpy2 not installed! Computation is done using standard Python libraries. This may take a while.")

try:
    import resource
except ImportError:
    resource = None

F = Fraction # for symbolic calcuations
HERE = Path(__file__).resolve().parent
DATA_DIRECTORY = HERE / 'entropy_data/angular'
COEFFICIENT_DIRECTORY = DATA_DIRECTORY / 'coefficients'
MAX_NODES = 2_000_000
MAX_DEPTH = 60
MAX_COEFFICIENTS = 256_000
MAX_LIVE_COEFFICIENTS = 4_000_000
JET_DIMENSION = 7  # xi_1, ..., xi_6 and the radial variable rho
ZERO_JET = (0,) * JET_DIMENSION
Z = (0, 0, 0)
J = {(12, 0, 0): F(1), (0, 6, 0): F(1), (0, 0, 4): F(1), Z: F(-1)} # J(\theta) = \theta_1^{12} + \theta_2^6 + \theta_3^4 - 1



# Sparse homogeneous differentiation and the production identities

# used to raise an error if some check fails
def require(condition, message):
    if not condition:
        raise ValueError(message)


# removes zero terms from a coefficient list (to keep the sparse polynomial representation)
def nonzero_terms(coefficients):
    return {p: c for p, c in coefficients.items() if c}


# class to represent a polynomial in (p_1,...p_6,p_\rho) <-> \xi_1^{p_1} ... \xi_6^{p_6} \rho^{p_{\rho}}
# implements standard calculations on these polynomials
class JetPolynomial(dict):
    """Sparse polynomials in the six derivatives and the radius.

    The exponent of the radius may be negative prior to normalization.
    The partial and shift operators differentiate through the radius.
    """

    # initialises polynomial
    def __init__(self, value=0):
        if isinstance(value, dict):
            super().__init__(nonzero_terms(value))
        else:
            super().__init__({ZERO_JET: Fraction(value)} if value else {})

    # addition of two polynomials by adding the coefficients of matching tuples
    def __add__(self, other):
        if not isinstance(other, JetPolynomial):
            other = JetPolynomial(other)
        z = defaultdict(Fraction, self)
        for p, c in other.items():
            z[p] += c
        return JetPolynomial(z)

    __radd__ = __add__

    # multiplication by -1
    def __neg__(self):
        return JetPolynomial({p: -c for p, c in self.items()})

    # substraction
    def __sub__(self, other):
        return self + (-other)

    # multiplication of two polynomials
    def __mul__(self, other):
        if not isinstance(other, JetPolynomial):
            return JetPolynomial({p: c*other for p, c in self.items()})
        z = defaultdict(Fraction)
        for p, c in self.items():
            for e, v in other.items():
                z[tuple(a+b for a, b in zip(p, e))] += c*v
        return JetPolynomial(z)

    __rmul__ = __mul__

    # calculates non-negative integer powers
    def __pow__(self, exponent):
        result = JetPolynomial(1)
        for _ in range(exponent):
            result = result*self
        return result

    # step for full partial differentiation (here, treat all variables as independent)
    def formal_partial(self, j):
        terms = {}
        for p, c in self.items():
            if p[j]:
                e = list(p)
                e[j] -= 1
                terms[tuple(e)] = c*p[j]
        return JetPolynomial(terms)

    # implement full partial differentiation via application of chain rule (using previous method for streamlining)
    def partial(self, j):
        result = self.formal_partial(j)
        # rho^12=xi1^12+xi2^6+xi3^4. Differentiate before setting rho=1.
        if j < 3:
            result += self.formal_partial(6)*radial_gradient[j]
        return result

    # apply the normal shift $\delta_\beta$, see (3.1)
    def shift(self, exponent):
        """Apply delta_exponent before normalizing the angular radius."""
        assert not self.formal_partial(5)
        return exponent*xi1*self + sum((self.partial(j)*xi_derivatives[j]
                                       for j in range(5)), JetPolynomial(0))

# convert exponents to a monomial
def monomial(exponents):
    return JetPolynomial({tuple(exponents): Fraction(1)})


xi = [monomial([int(j == k) for j in range(JET_DIMENSION)])
      for k in range(JET_DIMENSION)]
xi1, xi2, xi3, xi4, xi5, xi6, rho = xi
inverse_radius_11 = monomial((0, 0, 0, 0, 0, 0, -11)) # \rho^{-11}
radial_gradient = [xi1**11*inverse_radius_11,
                   xi2**5*inverse_radius_11*F(1, 2),
                   xi3**3*inverse_radius_11*F(1, 3)] # \nabla \rho (see proof of Lemma 3.9)
xi_derivatives = [xi[j+1] - xi1*xi[j] for j in range(5)] # \partial_x \xi
upper = [JetPolynomial(1), xi4, xi5]

# build \rho^w \theta_1^i \theta_2^j \theta_3^k in \xi variables
def weighted_monomial(weight, powers):
    i, j, k = powers
    return monomial((i, j, k, 0, 0, 0, weight-i-2*j-3*k))

# Assembles the left-hand sides of the inequalities in Proposition 3.1 (with G replaced by the reduced production introduced in Lemma 3.12)
def entropy_and_production(coefficients, convex, mobility):
    """Apply the grouped reduction to the complete density before rho=1."""
    energy = xi4**2
    flux = -6*xi3*xi4**2
    coercivity_flux = JetPolynomial(0)
    # add the remaining terms to the energy $F$ and the reduced production $G$ "flux".
    for (key, index), c in coefficients.items():
        if key == 'b': # add weight-homogeneous extension of \hat{b}(\theta)
            assert (index[0]+index[2]) % 2 == 0
            energy += c*weighted_monomial(8, index)
        elif key == 'coerce': # add energy corrector \rho^7 r_\theta
            assert (index[0]+index[2]) % 2 == 1
            coercivity_flux += c*weighted_monomial(7, index)
        else:
            tag, *places = key
            # checks mathematically necessary conditions (e.g. fplus, which encodes the terms in the \theta-polynomial that are supported on the $\theta_2 > 0$ piece, is at least quadratic in $\theta_2, hence index[1] >= 2 is neceesary)
            if tag == 'fplus':
                assert index[1] >= 2
                if not convex:
                    continue
            assert tag in ('f', 'fplus', 'q')
            if tag == 'q':
                assert len(places) == 2 and 1 <= places[0] <= places[1] <= 2
                assert index[2] == 0
            else:
                assert len(places) == 1 and places[0] in (0, 1, 2)
            upper_weight = sum((0, 4, 5)[p] for p in places)
            assert (index[0]+index[2]+upper_weight) % 2 == 1
            scalar = weighted_monomial(11-upper_weight, index) # build scalar so that every production correction has total weight eleven (hence 11 - current weight)
            if tag == 'q':
                assert all(power[-1] == 0 for power in scalar)
            for j in places:
                scalar *= upper[j]
            flux += c*scalar

    # The grouped reduction in Lemma 3.12 is applied to the full density.
    # The fixed -6*xi3*xi4**2 shift in flux cancels the sole cubic term.
    # The x-derivative of h^c R divided by h^c is shift(c).
    T0 = xi4 + mobility*xi1*xi3
    T1 = T0.shift(mobility + 1)
    T2 = T1.shift(mobility + 1)
    e1, e2, e3, e4 = [energy.partial(j) for j in range(4)] # ej = \partial_j F
    coefficient = 8*energy - xi1*e1 - xi2*e2 - xi3*e3 - xi4*e4 # first part of (3.15)
    lower = e2 - e3.shift(7) + e4.shift(7).shift(7) 
    production = coefficient*T0 + e1*T1 + lower*T2 + flux.shift(8+mobility) # Specifically, we compute the expression in (3.16) here
    coercivity = energy - Fraction(1, 100)*xi1**8 + coercivity_flux.shift(8)
    return production, coercivity

# set radius to one
def normalize(poly):
    """Set rho=1 after differentiation, retaining the original angular coordinates."""
    result = defaultdict(F)
    # sum same monomials after setting \rho = 1
    for (*powers, radius_power), value in poly.items():
        result[tuple(powers)] += value
    return nonzero_terms(result)

# polynomial division by J(\theta)
def surface_reduce(poly, surface):
    """Divide by the unit surface equation, monic of degree 12 in xi_1."""
    remainder = defaultdict(Fraction, poly)
    max_power = max((key[0] for key in poly), default=0)
    for power in range(max_power, 11, -1): # counts from highest power down
        for key in [key for key in remainder if key[0] == power]:
            coefficient = remainder.pop(key)
            for (i, j, k), value in surface.items():
                if i != 12:
                    reduced = (power-12, key[1]+j, key[2]+k, *key[3:]) # replaces \theta_1^{12}
                    remainder[reduced] -= coefficient*value
    return nonzero_terms(remainder) # return remainder after removing non-zero terms

# reads and converts rational strings to exact Fraction objects (and performs data checks before)
def read_coefficients(path):
    """Read the rational strings with their term group and monomial exponents."""
    with path.open(encoding="utf-8") as stream:
        data = json.load(stream)
    require(isinstance(data, dict) and set(data) == {'coefficients'},
            f"{path.name}: invalid coefficient table")
    records = data['coefficients']
    require(isinstance(records, list), f"{path.name}: coefficients must be a list")
    higher_counts = {"b": 0, "coerce": 0, "f": 1, "fplus": 1, "q": 2}
    coefficients = {}
    for record in records:
        require(isinstance(record, dict)
                and set(record) == {'group', 'higher_indices', 'powers', 'value'},
                f"{path.name}: invalid coefficient record")
        tag = record["group"]
        require(isinstance(tag, str) and tag in higher_counts,
                f"{path.name}: invalid term group")
        require(isinstance(record['higher_indices'], list)
                and isinstance(record['powers'], list),
                f"{path.name}: indices and powers must be lists")
        places = tuple(record["higher_indices"])
        powers = tuple(record["powers"])
        require(len(places) == higher_counts[tag], f"{path.name}: invalid higher indices")
        require(len(powers) == 3, f"{path.name}: invalid monomial")
        require(all(type(i) is int and i >= 0 for i in places + powers),
                f"{path.name}: indices and exponents must be nonnegative integers")
        group = (tag, *places) if places else tag
        key = (group, powers)
        require(key not in coefficients, f"{path.name}: repeated coefficient {key}")
        require(isinstance(record["value"], str), f"{path.name}: expected a rational string")
        coefficients[key] = Fraction(record["value"])
    return coefficients

# factors out common denominator from polynomial coefficients such that they become integers
def integer_polynomial(entry):
    """Represent a sparse rational polynomial by integers and a common denominator."""
    den = lcm(*(value.denominator for value in entry.values()))
    return {key: value.numerator*(den//value.denominator) for key, value in entry.items()}, den

# implements a product of two polynomials in integer representation
def multiply_polynomials(first, second):
    p, a = first # p : integer polynomial coefficients; a : denominator
    q, b = second
    result = {}
    for (i, j, k), v in p.items():
        for (x, y, z), w in q.items():
            key = i+x, j+y, k+z
            result[key] = result.get(key, 0) + v*w
    return {k: v for k, v in result.items() if v}, a*b

# returns the values of the Bernstein basis polynomials with degree d at $t$
def bernstein_weights(degree, t):
    return [comb(degree, j)*t**j*(1-t)**(degree-j) for j in range(degree+1)]


# reconstructs quadratic polynomial from its values using Lagrangian interpolation (necessary for q-corrector)
def interpolate_table(first, middle, last, t):
    """Quadratic interpolation of the exact values at s=0, 1/2, 1."""
    weights = ((1-t)*(1-2*t), 4*t*(1-t), t*(2*t-1))
    keys = first.keys() | middle.keys() | last.keys()
    return {key: sum(weight*table.get(key, F(0))
                     for weight, table in zip(weights, (first, middle, last), strict=True))
            for key in keys}


# calculates Bernstein interpolation in mobility exponent (everything is a polynomial in $\theta$)
def evaluate_bernstein_matrix(controls, t):
    weights = bernstein_weights(len(controls)-1, t)
    size = len(controls[0])
    result = [[None]*size for _ in range(size)]
    for i in range(size):
        for j in range(i, size):
            coeff = {}
            for matrix, weight in zip(controls, weights, strict=True):
                if not weight:
                    continue
                for key, value in matrix[i][j].items():
                    coeff[key] = coeff.get(key, 0) + weight*value
            result[i][j] = result[j][i] = nonzero_terms(coeff)
    return result


# reads a sparse polynomial and returns an integer prolynomial
def read_polynomial_entry(terms, label):
    require(isinstance(terms, list), f"{label}: expected a list of monomials")
    polynomial = {}
    for term in terms:
        require(isinstance(term, list) and len(term) == 2, f"{label}: invalid term")
        powers, coefficient = term
        require(isinstance(powers, list) and len(powers) == 3
                and all(type(e) is int and e >= 0 for e in powers),
                f"{label}: invalid exponents")
        require(isinstance(coefficient, str), f"{label}: expected a rational string")
        key = tuple(powers)
        value = Fraction(coefficient)
        require(value != 0 and key not in polynomial, f"{label}: zero or repeated monomial")
        polynomial[key] = value
    return integer_polynomial(polynomial)


# Standard-basis matrices and supplied polynomial diagonal factorizations (these are all polynomials in \theta_1, \theta_2, \theta_3 now)
# they are stored as, e.g., (F = Fraction)
# p = {
#    (1, 0, 0): F(1, 2),
#    (0, 1, 0): F(1, 3),
# }

# removes zeros and converts coefficients to Fraktions
def clean(p):
    return {k:F(c) for k,c in p.items() if c}

# computes p + scale q
def add(p, q, scale=F(1)):
    r=defaultdict(F,p)
    for k,c in q.items():r[k]+=scale*c
    return clean(r)

# computes scalar multiplication
def scale(p,c):
    return clean({k:c*x for k,x in p.items()})

# converts integer polynomial back to rational coefficients
def fp(pair):
    p,d=pair
    return {k:F(c,d) for k,c in p.items() if c}

# multiplies polynomials using the existing multiplication method for integer polynomials
def mul(p,q):
    return fp(multiply_polynomials(integer_polynomial(p),integer_polynomial(q)))

# adds a fixed tuple to every monomial (negative powers are admisible, in which case this is exact polynomial division)
def monomial_shift(p, powers):
    r={}
    for k,c in p.items():
        e=tuple(a+b for a,b in zip(k,powers))
        assert min(e)>=0, ('not divisible',k,powers)
        r[e]=c
    return r

# constructs the $\eta$ polynomials from the matrices, i.e.
# (1,\eta_4,\eta_5,\eta_6) B(\theta) (1,\eta_4,\eta_5,\eta_6)^T
# or
# (1,\eta_4) A(\theta) (1,\eta_4)^T
def quadratic_symbol(matrix):
    size=len(matrix)
    result=defaultdict(F)
    for i in range(size):
        for j in range(size):
            powers=[0,0,0]
            if i:powers[i-1]+=1
            if j:powers[j-1]+=1
            for key,c in matrix[i][j].items():result[(*key,*powers)]+=c
    return clean(result)


# Check the factorisation in (3.24)
# i.e. this does matrix multiplication with $\theta$-polynomials as entries
def check_factorization(matrix, factor, diagonal, multiplier, label):
    """Check multiplier*M=U*diag(diagonal)*U^T without deriving U or its diagonal."""
    for i in range(len(matrix)):
        for j in range(i, len(matrix)):
            reconstructed = {}
            for k, entry in enumerate(diagonal):
                if factor[i][k] and factor[j][k] and entry:
                    reconstructed = add(reconstructed,
                                        mul(entry, mul(factor[i][k], factor[j][k])))
            require(reconstructed == mul(multiplier, matrix[i][j]),
                    f'{label}: polynomial factorization identity failed at ({i},{j})')


# reads and checks the supplied factorisation:
# - checks that the data is supplied in expected form
# - implements two helper functions:
#   - polynomial: returns polynomial coefficients by calling previous methods "read_polynomial_entry" and "fp" for integer polynomials
#   - matrix: checks dimensions, calls polynomial to read all entries and checks symmetry (if flagged)
# - returns the matrices and the relevant diagonal polynomials (the transformation matrices are discarded once the factorisation is verified)
def read_matrices(path):
    """Read and check the supplied factorizations of both matrix families."""
    with gzip.open(path,'rt') as stream:w=json.load(stream)
    require(isinstance(w,dict) and set(w)=={'format','basis','interval','energy','production'},
            'Invalid matrix witness fields')
    require(w['format']=='angular-factorized-standard-basis-v1', 'Unsupported matrix witness format')
    require(w['basis']==['1','eta4','eta5','eta6'], 'Incorrect production basis')
    require(w['interval']==['1874/625','7/2'], 'Incorrect mobility interval')
    require(isinstance(w['energy'],dict) and isinstance(w['production'],dict)
            and set(w['energy'])==set(w['production'])=={'concave','convex'},
            'Incorrect matrix regions')
    def polynomial(terms,label):
        return fp(read_polynomial_entry(terms,label))
    def matrix(rows,size,label,symmetric=False):
        require(isinstance(rows,list) and len(rows)==size
                and all(isinstance(row,list) and len(row)==size for row in rows),
                f'{label}: incorrect matrix shape')
        result=[[polynomial(p,label) for p in row] for row in rows]
        if symmetric:
            require(all(result[i][j]==result[j][i] for i in range(size) for j in range(size)),
                    f'{label}: matrix is not symmetric')
        return result
    one={Z:F(1)}
    energy={}
    production={}
    # for each of the pieces do
    for name in ['concave','convex']:
        record=w['energy'][name]
        require(isinstance(record,dict) and set(record)=={'matrix','factor','diagonal'},
                f'{name}: invalid energy factorization fields')
        # reads matrix, transformation and relevant diagonal entry $E$; validity check is E \geq 0, see (3.25)
        A=matrix(record['matrix'],2,f'{name} energy matrix',True) # checks A-symmetry
        V=matrix(record['factor'],2,f'{name} energy factor')
        E=polynomial(record['diagonal'],f'{name} energy diagonal')
        check_factorization(A,V,[E,one],one,f'{name} energy') # checks that factorisation is valid
        energy[name]=dict(matrix=A,diagonal=E)
        # for each of the four production nodes (relevant for the $n$-interpolation):
        # read the matrix $B_j$, the transformation $U_j$ and the relevant diagonal polynomials $d_j$ and $D_j$ and the scalar \lambda_j
        records=w['production'][name]
        require(isinstance(records,list) and len(records)==4, 'Expected four mobility controls')
        production[name]=[]
        for i,record in enumerate(records):
            label=f'{name} production {i}'
            require(isinstance(record,dict)
                    and set(record)=={'matrix','factor','scale','diagonal','positive_constants'},
                    f'{label}: invalid factorization fields')
            B=matrix(record['matrix'],4,label+' matrix',True) # checks B-symmetry
            U=matrix(record['factor'],4,label+' factor')
            d=polynomial(record['scale'],label+' scale')
            D=polynomial(record['diagonal'],label+' diagonal')
            constants=record['positive_constants']
            require(isinstance(constants,list) and len(constants)==2
                    and all(isinstance(c,str) for c in constants),
                    f'{label}: expected two rational constants')
            constants=list(map(F,constants))
            require(all(c>0 for c in constants),f'{label}: diagonal constants must be positive') # diagonal constant \lambda_j
            require(constants[1]==2,f'{label}: lambda6 must equal two') # checks D_{44} entry (corresponding to \eta_4^2)
            require(bool(d),f'{label}: scale must be a nonzero polynomial')
            check_factorization(B,U,[D,one,scale(d,constants[0]),scale(d,constants[1])],d,label)
            production[name].append(dict(standard_basis_matrix=B,scale=d,diagonal=D))
    return energy,production


## First part of the verification:
# this method checks the matrix identities required for verification across the range of mobility exponents
# it does not verify the required positivity conditions
def build_matrices(matrix_path=None):
    if not __debug__:
        raise RuntimeError('Run ordinary Python without -O to enable exact algebra checks.')
    started=time.perf_counter()
    left,right=F(1874,625),F(7,2)
    matrix_path = DATA_DIRECTORY/'matrices.json.gz' if matrix_path is None else Path(matrix_path)
    energy_records,production=read_matrices(matrix_path) # read the supplied matrices to obtain the matrix and the relevant diagonal polynomials
    energy={}
    for name in ['concave','convex']: # split between the two pieces of $\Sigma$
        energy[name]=energy_records[name]['matrix']
        energy[name+'_scalar']=energy_records[name]['diagonal']
        for item in production[name]:
            if name=='concave':
                item['diagonal_div_v2']=monomial_shift(item['diagonal'],(0,0,-2)) # this is the $H_j = \theta_3^{-2} D_{-,j}$ in the verification
    # Independent production identities at four nodes, hence throughout n.
    tables=[read_coefficients(COEFFICIENT_DIRECTORY/name)
            for name in ['n-left.json','n-mid.json','n-right.json']] # read the data to reconstruct the production shift (quadratic in $n$, hence three values suffice)
    # helper function: extract coefficients of the angular density \hat{b}; and the coefficients of the $f$-corrector $r_\theta$
    def energy_terms(table):
        return {key:value for key,value in table.items()
                if value and key[0] in ('b','coerce')}
    assert energy_terms(tables[0])==energy_terms(tables[1])==energy_terms(tables[2]) # check that $f$ and $r$ are independent of $n$
    assert 8<=7*(left-F(3,2)) ### VERIFICATION: check exponent admissibility
    for convex,name in [(False,'concave'),(True,'convex')]: # treat pieces again separately
        for node in range(4): # iterate over four $n$-nodes
            t=F(node,3);n=(1-t)*left+t*right # calcuate evaluation point
            table=interpolate_table(*tables,t) # evaluate shift at node
            raw,raw_energy=entropy_and_production(table,convex,n) # left-hand-sides of production and entropy conditions
            matrix=evaluate_bernstein_matrix([x['standard_basis_matrix'] for x in production[name]],t) # Bernstein interpolation at node
            actual=quadratic_symbol(matrix) # evaluate right-hand side in production condition
            expected=normalize(raw) # factor out radius in production lhs to compare with "actual"
            ### VERIFICATION: verify production identity
            assert not surface_reduce(add(actual,expected,-1),J) # computes difference in production condition and perform polynomial division to check if it vanishes on the surface
            if node==0: #### VERIFICATION: verify the entropy identity
                expected=normalize(raw_energy)
                actual=quadratic_symbol(energy[name])
                assert not surface_reduce(add(actual,expected,-1),J)
    return dict(energy=energy,production=production,interval=(left,right),seconds=time.perf_counter()-started) # return verified conditions


# Equations are checked. Below, the methods for verifying positivity are implemented

# set up verification jobs list for the parallelisation
def jobs(data):
    """The eighteen required assertions, independently of data ordering."""
    for half in ('concave', 'convex'):
        yield half+'-energy', half, data['energy'][half+'_scalar'], False
        for i, record in enumerate(data['production'][half]):
            yield f'{half}-{i}-diagonal', half, record['scale'], False
            key = 'diagonal_div_v2' if half == 'concave' else 'diagonal'
            yield f'{half}-{i}-determinant', half, record[key], half == 'convex'


#### the next methods deal with the sign of D_{-,j}:
# 1) building and verification of the quadratic form (3.26)
# 2) Obtain bounds on the coefficients on the domain relevant for Lemma 3.18
# 3) check that the conditions of Lemma 3.18 are satisfied

# Verifies the decomposition (3.26) and constructs the matrix of the quadratic form.
def quadratic_decomposition(poly, method):
    """Construct H with poly=(u,v) H (u,v)^T, checking the exact identity."""
    require(method in ('allocate', 'radial'), 'Unknown local decomposition')
    result = [{}, {}, {}] # to store H11, H12, H22
    for (i, j, k), a in poly.items(): # processes one monomial at a time
        require(j+k >= 2, 'Local determinant does not vanish to order two')
        if method == 'radial': # unused in current verification
            total = (j+k)*(j+k-1)
            pieces = [(0, j*(j-1), (i, j-2, k)),
                      (1, j*k, (i, j-1, k-1)),
                      (2, k*(k-1), (i, j, k-2))]
            for index, coefficient, exponent in pieces:
                if coefficient:
                    p = result[index]
                    p[exponent] = p.get(exponent, F(0)) + a*F(coefficient, total)
        else: # if allocate method: \theta_2-degree \geq 2, then it goes into H11, if = 1 it goes into H12, if = 0 it goes into H22
            if j >= 2:
                index, exponent = 0, (i, j-2, k)
            elif j:
                index, exponent, a = 1, (i, j-1, k-1), a/2
            else:
                index, exponent = 2, (i, j, k-2)
            p = result[index]
            p[exponent] = p.get(exponent, F(0)) + a
    reconstructed = add(monomial_shift(result[0], (0, 2, 0)),
                             monomial_shift(result[1], (0, 1, 1)), F(2))
    reconstructed = add(reconstructed, monomial_shift(result[2], (0, 0, 2)))
    require(clean(reconstructed) == clean(poly), 'Local polynomial identity failed') # verify that the decomposition was successfull
    return result # return decomposition

# obtain exact local bounds on the relevant domain for lemma 3.18
def local_bounds(poly, delta, method):
    """Exact bounds for H on q in [1-delta^4-delta^6,1], |u|,|v|<=delta."""
    require(F(0) < delta <= F(1, 2), 'Unsupported local radius')
    result = []
    delta_q = delta**4 + delta**6
    for entry in quadratic_decomposition(poly, method):
        # Substitute q=1-r and bound the nonconstant terms by absolute values.
        centered = {}
        for (i, j, k), a in entry.items():
            for degree in range(i+1):
                e = (degree, j, k)
                centered[e] = centered.get(e, F(0)) + a*comb(i, degree)*(-1)**degree
        constant = centered.get((0, 0, 0), F(0))
        error = sum(abs(a)*delta_q**i*delta**(j+k)
                    for (i, j, k), a in centered.items() if i+j+k)
        result.append((constant-error, constant+error))
    return result

# verifies that lemma 3.18 applies
def check_local(poly, record):
    require(isinstance(record, dict) and set(record) == {'delta', 'method', 'bounds'},
            'Invalid local certificate record')
    require(isinstance(record['delta'], str), 'Local radius must be an exact rational string')
    delta = F(record['delta'])
    bounds = local_bounds(poly, delta, record['method'])
    # Stored bounds are informational but must agree with the recomputation.
    expected = [[str(a), str(b)] for a, b in bounds]
    require(record['bounds'] == expected, 'Stored local bounds disagree with exact computation')
    (alo, _), (blo, bhi), (clo, _) = bounds
    require(alo > 0 and clo > 0 and alo*clo > max(abs(blo), abs(bhi))**2,
            'Local determinant matrix is not certified positive definite') # check that the coefficient bounds satisfy lemma 3.18
    return delta # returns \delta for which the verification works though this quadratic form. Relevant for the tree decomposition.


### Caclulation of corresponding Bernstein coefficients along box decompositions

# reads supplied tree decomposition and checks that it is in the expected form
def read_trees(directory, required):
    expected = {name+'.json.gz' for name, *_ in required}
    paths = {p.name: p for p in directory.glob('*.json.gz')}
    require(set(paths) == expected, 'Missing or unexpected subdivision tree files')
    records = {}
    for name, half, _, needs_local in required:
        with gzip.open(paths[name+'.json.gz'], 'rt', encoding='utf-8') as stream:
            text = stream.read(8*2**20+1)
        require(len(text) <= 8*2**20, 'Subdivision tree file exceeds its size limit')
        record = json.loads(text)
        require(isinstance(record, dict)
                and set(record) == {'name', 'half', 'shape', 'preorder', 'local', 'statistics'},
                'Invalid subdivision tree record')
        require(record['name'] == name and record['half'] == half,
                'Subdivision tree belongs to the wrong assertion')
        require((record['local'] is not None) == needs_local,
                'Local certificate belongs only to a convex determinant')
        shape = record['shape']
        require(isinstance(shape, list) and len(shape) == 4
                and all(type(n) is int and 1 <= n <= 128 for n in shape)
                and shape[-1] == 1, 'Invalid scalar Bernstein tensor shape')
        records[name] = record
    return records

# Given a polynomial, we want to make a change of basis to Bernstein polynomials
# this method builds the transformation matrix that facilitates the change of basis
@cache
def transform_matrix(degree, left, right):
    """Integer matrix T and D with T/D converting powers to Bernstein.

    If x=L+(R-L)t, the coefficient of degree-i monomial x**i in the
    degree-n Bernstein basis at position k is

        sum_{j<=min(i,k)} C(i,j) L**(i-j) (R-L)**j C(k,j)/C(n,j).

    A common endpoint denominator B and lcm_j C(n,j) clear every
    denominator exactly. This also covers non-dyadic rational boxes.
    """
    require(type(degree) is int and 0 <= degree < 128, 'Unsupported Bernstein degree')
    left, right = Fraction(left), Fraction(right)
    require(left < right, 'A Bernstein interval must have positive length')
    endpoint_den = lcm(left.denominator, right.denominator)
    a = left.numerator*(endpoint_den//left.denominator)
    b = right.numerator*(endpoint_den//right.denominator)
    binomial_den = lcm(*(comb(degree, j) for j in range(degree+1)))
    rows = []
    # construction of the transformation matrix
    for k in range(degree+1):
        terms = []
        for i in range(degree+1):
            value = endpoint_den**(degree-i)*sum(
                comb(k, j)*(binomial_den//comb(degree, j))*comb(i, j)
                *(b-a)**j*a**(i-j) for j in range(min(i, k)+1))
            if value:
                terms.append((i, Integer(value)))
        rows.append(tuple(terms))
    return tuple(rows), Integer(binomial_den*endpoint_den**degree)


# apply the transformation along one coordinate of an array
def transform_axis(coefficients, axis, interval):
    row = np.moveaxis(coefficients, axis, 0)
    matrix, denominator = transform_matrix(len(row)-1, *map(Fraction, interval))
    result = np.empty_like(row)
    for k, terms in enumerate(matrix):
        result[k] = Integer(0)
        for i, weight in terms:
            if weight == 1:
                result[k] += row[i]
            else:
                result[k] += row[i]*weight
    return np.moveaxis(result, 0, axis), denominator


# use the previous two methods to construct the full bernstein coefficients
def bernstein_coefficients(polys, bounds):
    """Convert sparse rational polynomials to an exact four-axis tensor.

    Each input polynomial is (integer-coefficient dict, positive integer
    denominator), with exponent triples as keys. The tensor's last axis
    indexes polynomials; the preceding three axes are Bernstein indices.
    """
    require(isinstance(polys, (list, tuple)) and len(polys) > 0, 'Expected polynomials')
    require(len(bounds) == 3 and all(len(interval) == 2 for interval in bounds),
            'Expected three rational intervals')
    exponents = []
    for coefficients, denominator in polys:
        require(isinstance(coefficients, dict), 'Expected sparse integer coefficients')
        require(isinstance(denominator, (int, Integer)) and not isinstance(denominator, bool)
                and denominator > 0, 'Polynomial denominator must be a positive integer')
        for powers, value in coefficients.items():
            require(isinstance(powers, tuple) and len(powers) == 3
                    and all(type(e) is int and 0 <= e < 128 for e in powers),
                    'Invalid polynomial exponents')
            require(isinstance(value, (int, Integer)) and not isinstance(value, bool),
                    'Polynomial coefficients must be integers')
            if value:
                exponents.append(powers)
    shape = tuple(1+max((powers[j] for powers in exponents), default=0) for j in range(3))
    require(prod(shape)*len(polys) <= 2_000_000, 'Bernstein tensor exceeds its size limit')
    denominator = Integer(lcm(*(int(d) for _, d in polys)))
    tensor = np.empty((*shape, len(polys)), dtype=object)
    tensor.fill(Integer(0))
    for index, (coefficients, den) in enumerate(polys):
        multiplier = denominator//den
        for powers, value in coefficients.items():
            if value:
                tensor[(*powers, index)] = Integer(value)*multiplier
    for axis, interval in enumerate(bounds):
        tensor, extra_denominator = transform_axis(tensor, axis, interval)
        denominator *= extra_denominator
    return tensor, denominator


# checks that the input argument data is a proper Bernstein representation (i.e. that the structure is correct)
def validate_tensor(data):
    require(isinstance(data, tuple) and len(data) == 2, 'Expected exact Bernstein tensor pair')
    coefficients, denominator = data
    require(isinstance(coefficients, np.ndarray) and coefficients.dtype == object
            and coefficients.ndim == 4 and all(1 <= n <= 128 for n in coefficients.shape[:3])
            and coefficients.shape[-1] >= 1, 'Expected an integer object Bernstein tensor')
    require(isinstance(denominator, (int, Integer)) and not isinstance(denominator, bool)
            and denominator > 0, 'Bernstein denominator must be a positive integer')
    return coefficients, denominator


# computes the Bernstein coefficients of the child box (after cutting the parent box in half along one coordinate axis) after bisection.
def bisect_coefficients(data, axis):
    """Return exact left/right midpoint restrictions along one coordinate.

    At de Casteljau level j the unaveraged sums have denominator D*2**j.
    Multiplying its endpoint numerators by 2**(n-j) puts both resulting
    degree-n tensors over the common denominator D*2**n.
    """
    coefficients, denominator = validate_tensor(data)
    require(type(axis) is int and 0 <= axis < 3, 'Invalid subdivision axis')
    row = np.moveaxis(coefficients, axis, 0)
    order = len(row)
    left, right = np.empty_like(row), np.empty_like(row)
    for j in range(order):
        factor = Integer(1 << (order-1-j))
        left[j] = row[0]*factor
        right[-j-1] = row[-1]*factor
        if len(row) > 1:
            row = row[:-1] + row[1:]
    child_denominator = denominator << (order-1)
    return ((np.moveaxis(left, 0, axis), child_denominator),
            (np.moveaxis(right, 0, axis), child_denominator))


# performs a similar reduction, but keeps only one child (selected by side)
def restrict_half(data, axis, side):
    """Return one exact midpoint child without allocating its sibling."""
    coefficients, denominator = validate_tensor(data)
    require(type(axis) is int and 0 <= axis < 3, 'Invalid subdivision axis')
    require(type(side) is int and side in (0, 1), 'Invalid subdivision side')
    row = np.moveaxis(coefficients, axis, 0)
    order = len(row)
    result = np.empty_like(row)
    for j in range(order):
        factor = Integer(1 << (order-1-j))
        result[j if side == 0 else -j-1] = row[0 if side == 0 else -1]*factor
        if len(row) > 1:
            row = row[:-1] + row[1:]
    return np.moveaxis(result, 0, axis), denominator << (order-1)


# checks if all Bernstein coefficients on a box are positive
def positive_on_box(data):
    """Exact coefficient positivity; the positive denominator cancels."""
    coefficients, _ = validate_tensor(data)
    require(coefficients.shape[-1] == 1, 'Expected scalar Bernstein coefficients')
    return all(value > 0 for value in coefficients.flat)


### Methods for handling of the box-decomposition trees

# discards a box based on checks of the sign of minima and maxima of $J(\theta)$ as described below Lemma 3.15
def misses_surface(box):
    """Exclude J=q^12+u^6+v^4-1=0 by exact rational extrema."""
    minima, maxima = [], []
    for (lo, hi), power in zip(box, (12, 6, 4)):
        minima.append(F(0) if lo <= 0 <= hi else min(abs(lo), abs(hi))**power)
        maxima.append(max(abs(lo), abs(hi))**power)
    return sum(maxima) < 1 or sum(minima) > 1


# checks if a box is local to the known zero that is handled via the quadratic-form argument
def local_box(box, delta):
    return (0 <= box[1][0] <= box[1][1] <= delta
            and max(abs(x) for x in box[2]) <= delta)


# Verify the geometric tree conditions, i.e. that the the tree completely coveres the relevant part of the coefficient space.
# the checked claims for the leafs are: X -> leaf misses the angular surface; L -> leaf lies within local region handled by quadratic form
# the final flag is P which marks a positivity check using Bernstein coefficients
# Every point is then contained in a leaf which is either flagged with P, X, or L. Therefore, the algorithm can indeed cerify positivity.
# the tree also records along which axis (0,1,2) there is a split
def checked_tree(half, record, delta=None):
    """Check the complete covering tree and all geometric leaf assertions.

    The returned flag for a node says whether any positive leaf lies below it.
    Excluded and locally certified subtrees require no Bernstein coefficients.
    Every node is nevertheless parsed and every declared X/L claim checked.
    """
    require(half in ('concave', 'convex'), 'Unknown sign region')
    if delta is not None:
        require(isinstance(delta, (int, F)) and 0 < delta <= F(1, 2),
                'Unsupported local radius')
    tags = record['preorder']
    require(isinstance(tags, str) and 1 <= len(tags) <= MAX_NODES
            and set(tags) <= set('012PXL'), 'Invalid subdivision tree encoding')
    root = ((F(0), F(1)), (F(-1), F(0)) if half == 'concave' else (F(0), F(1)),
            (F(-1), F(1)))
    children = [None]*len(tags)
    needed = [False]*len(tags)
    counts = dict(nodes=0, P=0, X=0, L=0, depth=0)

    # helper method: recursively checks one entire subtree; also computes "needed" which flags a requested positivity checks
    def visit(index, box, depth):
        require(index < len(tags), 'Subdivision tree is missing a child')
        tag = tags[index]
        counts['nodes'] += 1
        counts['depth'] = max(counts['depth'], depth)
        if tag in 'PXL':
            counts[tag] += 1
            if tag == 'P':
                needed[index] = True
            elif tag == 'X':
                require(misses_surface(box), 'Excluded leaf meets the surface bounds')
            else:
                require(half == 'convex' and delta is not None and local_box(box, delta),
                        'Local leaf is outside the certified neighborhood')
            return index+1
        require(depth < MAX_DEPTH, 'Subdivision tree exceeds its depth limit')
        axis = int(tag)
        lo, hi = box[axis]
        mid = (lo+hi)/2
        left = index+1
        right = visit(left, box[:axis]+((lo, mid),)+box[axis+1:], depth+1)
        after = visit(right, box[:axis]+((mid, hi),)+box[axis+1:], depth+1)
        children[index] = (axis, left, right)
        needed[index] = needed[left] or needed[right]
        return after

    end = visit(0, root, 0)
    require(end == len(tags), 'Subdivision tree has unused trailing nodes')
    return children, needed, counts


# Verify that every leaf that has a P (positivity) flag in fact has positive Bernstein coefficients
def replay(coefficients, half, record, delta=None):
    """Prove every P leaf using its exact tensor, and check full coverage."""
    values, denominator = validate_tensor(coefficients)
    require(isinstance(values, np.ndarray) and values.ndim == 4
            and values.dtype == object and values.shape[-1] == 1,
            'Expected an exact scalar Bernstein tensor')
    require(record['shape'] == list(values.shape), 'Incorrect Bernstein tensor shape')
    require(all(1 <= n <= 128 for n in values.shape[:3]), 'Unsupported Bernstein degree')
    require(values.size <= MAX_COEFFICIENTS, 'Bernstein tensor exceeds its resource limit')
    children, needed, counts = checked_tree(half, record, delta)
    stack = [(values, denominator, 0)] if needed[0] else []
    live = values.size if stack else 0
    while stack:
        values, denominator, index = stack.pop()
        live -= values.size
        split = children[index]
        if split is None:
            require(positive_on_box((values, denominator)),
                    'Positive leaf fails its exact Bernstein sign test')
            continue
        axis, left, right = split
        # A degree-d midpoint restriction has denominator 2^d times the
        # parent denominator. This is an exact rational representation.
        if needed[left] and needed[right]: # if both subtrees check, compute Bernstein coefficients for both childen
            require(live+2*values.size <= MAX_LIVE_COEFFICIENTS,
                    'Subdivision exceeds its live coefficient budget')
            left_data, right_data = bisect_coefficients((values, denominator), axis)
            stack.append((*right_data, right))
            stack.append((*left_data, left))
            live += 2*values.size
        else: # if only one is needed calcuate only Bernstein coefficients for one child
            require(needed[left] or needed[right], 'Unneeded coefficient subtree')
            require(live+values.size <= MAX_LIVE_COEFFICIENTS,
                    'Subdivision exceeds its live coefficient budget')
            side = int(needed[right])
            restricted = restrict_half((values, denominator), axis, side)
            stack.append((*restricted, right if side else left))
            live += values.size
    return counts

# only memory reporting
def peak_rss_bytes():
    if resource is None:
        return None
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == 'darwin' else value*1024)


# each job handles the positivity check for one scalar function.
# this function coordinates this positivity check by calling "check_local", "bernstein_coefficients" and "replay".
def verify_job(task):
    name, half, poly, needs_local, record = task
    started = time.perf_counter()
    delta = check_local(poly, record['local']) if needs_local else None
    bounds = [[0, 1], [-1, 0] if half == 'concave' else [0, 1], [-1, 1]]
    coefficients = bernstein_coefficients([integer_polynomial(poly)], bounds)
    conversion_seconds = time.perf_counter()-started
    counts = replay(coefficients, half, record, delta)
    return dict(name=name, **counts, seconds=time.perf_counter()-started,
                root_conversion_seconds=conversion_seconds, peak_rss_bytes=peak_rss_bytes())


# main coordination method for the verification jobs
# also implements the parallelisation of jobs.
def verify(matrix_path=None, tree_directory=None, *, only=None, metrics_path=None, workers=1):
    if not __debug__:
        raise RuntimeError('Run ordinary Python without -O to enable exact algebra checks.')
    started = time.perf_counter()
    require(type(workers) is int and 1 <= workers <= 16, 'Worker count must be between 1 and 16')
    matrix_path = DATA_DIRECTORY/'matrices.json.gz' if matrix_path is None else Path(matrix_path)
    tree_directory = DATA_DIRECTORY/'subdivisions' if tree_directory is None else Path(tree_directory)

    ## verification of the matrix equations (no positiviy check)
    data = build_matrices(matrix_path) 
    required = list(jobs(data))
    require(len(required) == 18, 'Expected eighteen scalar assertions')

    # loads and validates the supplied trees
    records = read_trees(tree_directory, required) 

    # potential restriction to only partial verification on the positivity checks (default is full verification)
    if only is not None:
        require(only in {name for name, *_ in required}, 'Unknown scalar assertion')
        required = [job for job in required if job[0] == only]
    results = []
    print('Exact Bernstein arithmetic:', INTEGER_BACKEND, flush=True)
    tasks = [(*job, records[job[0]]) for job in required]

    # helper function for reporting
    def report(result):
        results.append(result)
        counts = {key: result[key] for key in ('nodes', 'P', 'X', 'L', 'depth')}
        print(result['name'], counts, f"{result['seconds']:.3f}s", flush=True)

    # if only one worker, call each task sequentially
    if workers == 1:
        for task in tasks:
            report(verify_job(task))
    else: # set up parallel task processing; Each worker checks a complete scalar positivity independently.
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(verify_job, task) for task in tasks]
            for future in as_completed(futures):
                report(future.result())
        order = {job[0]: i for i, job in enumerate(required)}
        results.sort(key=lambda result: order[result['name']])
    if only is None: # report full verification success only if full verification took place
        print('Verified the standard basis (1, eta4, eta5, eta6) on both theta2 sign regions '
              'for every n in [1874/625, 7/2], with slope coefficient 1/100 '
              'and nonnegative shifted production, using exact rational Bernstein coefficients.',
              flush=True)
    else:
        print('Verified selected scalar assertion only:', only, flush=True)

    # build report metrics
    metrics = dict(status='passed', complete_verification=only is None,
                   arithmetic='exact rational Bernstein coefficients',
                   integer_backend=INTEGER_BACKEND,
                   workers=workers,
                   wall_seconds=time.perf_counter()-started,
                   parent_peak_rss_bytes=peak_rss_bytes(), jobs=results,
                   largest_worker_peak_rss_bytes=max((r['peak_rss_bytes'] for r in results
                                                      if r['peak_rss_bytes'] is not None), default=None),
                   totals={key: sum(r[key] for r in results) for key in ('nodes', 'P', 'X', 'L')},
                   maximum_depth=max(r['depth'] for r in results),
                   source_hashes={name: hashlib.sha256((HERE/name).read_bytes()).hexdigest()
                                  for name in ('verify_angular.py',)})
    if metrics_path is not None:
        Path(metrics_path).write_text(json.dumps(metrics, indent=2)+'\n')
    print(f"Elapsed {metrics['wall_seconds']:.2f}s with {workers} worker(s).", flush=True)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--matrix', type=Path, help='Override the supplied matrix data file')
    parser.add_argument('--trees', type=Path, help='Override the supplied subdivision directory')
    parser.add_argument('--only', help='Check one named scalar assertion; not a full verification')
    parser.add_argument('--metrics', type=Path, help='Write successful run metrics as JSON')
    parser.add_argument('--workers', type=int, default=1,
                        help='Independent scalar checks in parallel (default: 1)')
    args = parser.parse_args()
    verify(args.matrix, args.trees, only=args.only, metrics_path=args.metrics, workers=args.workers)
