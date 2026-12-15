# Verify seven polynomial entropy families on n in [87/38, 2999/1000].

import argparse
import gzip
import json
from fractions import Fraction as Q
from functools import cache
from math import comb
from pathlib import Path
from re import fullmatch

# check if gmpy2 is installed
try:
    from gmpy2 import mpz as factor_int
except ImportError:
    factor_int = int
    print("gmpy2 not installed! Computation is done using standard Python libraries. This may take a while.")

# error message if condition is false
def require(condition, message):
    if not condition:
        raise ValueError(message)


# Adds one monomial with exponents powers and coefficient value to the existing polynomial poly
def add_term(poly, powers, value):
    if value:
        poly[powers] = poly.get(powers, 0) + value # adds coefficients, if poly does not already contain such monomial, it creates one
        if not poly[powers]: # if resulting sum is zero, the monomial is removed from poly
            del poly[powers]

# multiplication of monomials. The multiindices defining a touple are stored as touples.
def add_powers(left, right):
    return tuple(a + b for a, b in zip(left, right))


# Returns all monomials of a prescribed weight and order (used for providing bases for the polynomial spaces $V_m$)
# the method is implemented recursively
@cache
def partitions(weight, order):
    if order == 0:
        return [()] if weight == 0 else []
    return [p + (e,) for e in range(weight // order + 1)
            for p in partitions(weight - e * order, order - 1)]

# builds the basis for weight, and specifies the length of the tuples (filled with zeros)
def basis(weight, length):
    """Monomials of a given weight, in the order used in the entropy data."""
    return [p + (0,) * (length - weight) for p in partitions(weight, weight)]

# builds a linear combination of polynomials with coefficients scalars
def combine(polynomials, scalars):
    result = {}
    for poly, scalar in zip(polynomials, scalars):
        if scalar:
            for p, c in poly.items():
                add_term(result, p, scalar * c)
    return result

# multiplies two polynomials
def multiply(left, right):
    result = {}
    for p, a in left.items():
        for q, b in right.items():
            add_term(result, add_powers(p, q), a * b)
    return result

# calculate the transformed shift D_{exponent} of a polynomial poly
# uses the formula D_b P = b Z_1 P + \sum_{j} Z_{j+1} \partial_j P
def shift(poly, exponent):
    """Apply D_b to a polynomial in the transformed Z coordinates."""
    result = {}
    for p, c in poly.items():
        # build b Z_1 P and add it to results
        q = list(p)
        q[0] += 1
        add_term(result, tuple(q), c * exponent)
        q[0] -= 1
        # builds the sum over $Z_{j+1} \partial_P and adds each term to result
        for j, power in enumerate(p[:-1]):
            if power:
                q[j] -= 1 # differntiation
                q[j + 1] += 1 # multiplication with Z_{j+1}
                add_term(result, tuple(q), c * power)
                q[j] += 1
                q[j + 1] -= 1
    return result

# converts hexadecimal strings to arbitrary precision integers
def factor_integer(value):
    """Factor data use signed hexadecimal strings, including for large integers."""
    require(isinstance(value, str) and fullmatch(r"0|-?[1-9a-f][0-9a-f]*", value),
            "Expected a hexadecimal integer in LDL factors")
    return factor_int(value, 16)

# checks if an integer devision has remainder zero. This is relevant for the matrix factorisation.
def exact_quotient(numerator, denominator):
    quotient, remainder = divmod(numerator, denominator)
    require(remainder == 0, "Inconsistent denominator in LDL factors")
    return quotient

# loads a factorisation of the matrix $M = L D L^T$. This method only reads the data. They are handled in unpack_factor
def read_factor(directory, name):
    require(isinstance(name, str) and fullmatch(r"factors/[a-zA-Z0-9_-]+[.]json[.]gz", name),
            "Expected a relative Gram factor file in factors/")
    with gzip.open(directory / name, "rt", encoding="utf-8") as stream:
        return json.load(stream)

# method takes the input from read_factor and extracts the matrices $L$, $D$ and reconstructs the symmetric matrix $M$
# record: input from read_factor
# size: dimension $N$ of the $N \times $N$ matrix
# data: 
#   columns of L are [c_1/s, c_2/s,...] and are stored as [s, [c_1,c_2,...]]
#   q is a common scale
#   pivot pairs [a_j,b_j]: D_jj = a_j/(q b_j)
########################################################################
# validation check: positive definiteness iff q > 0, a_j > 0, bs_j > 0 #
########################################################################
def unpack_factor(record, size):
    """Reconstruct the packed upper triangle of M = L D L^T over the rationals.

    For qM integral let p[j] be its leading minor through column j, p[-1]=1.
    The j-th scaled pivot is p[j]/p[j-1]; the integer column is p[j]*L[:,j].
    Starting with the last column undoes one fraction-free elimination at a time.
    """
    # read the data and verify its form
    require(isinstance(record, dict) and set(record) == {"L", "D"}, "Expected L and D")
    diagonal, columns = record["D"], record["L"] # store D and L (still hexadecimal strings)
    require(isinstance(diagonal, dict) and set(diagonal) == {"denominator", "pivots"},
            "Invalid diagonal factor")
    scale = factor_integer(diagonal["denominator"]) # converts hexadecimal denominator into integers
    pivots = diagonal["pivots"] # extracts pivots (still strings)
    require(scale > 0 and isinstance(columns, list) and isinstance(pivots, list)
            and len(columns) == len(pivots) == size, "Incorrect Gram factor size or scale") # check size and that q > 0
    
    # check the signs of the diagnoal entries; start a list of leading minors and build it iteratively
    minors = [1]
    for pivot in pivots:
        require(isinstance(pivot, list) and len(pivot) == 2, "Invalid LDL pivot") # must have form [a,b]
        a, b = map(factor_integer, pivot) # store values
        require(a > 0 and b > 0, "Expected a positive LDL pivot") # check b_j > 0 and c_j > 0
        minors.append(exact_quotient(minors[-1] * a, b)) # calculates next minor and appends it

    # build the matrix $M$; each row only holds the upper triangular values
    rows = [None] * size
    for j in reversed(range(size)):
        column = columns[j]
        require(isinstance(column, list) and len(column) == 2
                and isinstance(column[1], list) and len(column[1]) == size-j-1, # check that column j has N-j-1 entries (subdiagonal entries)
                "Invalid lower triangular column")
        denominator = factor_integer(column[0]) # denominator of the numbers in column j
        require(denominator > 0 and (column[1] or denominator == 1),
                "Invalid lower triangular denominator")
        previous, pivot = minors[j:j+2] # extract entries j and j+1 from minors
        multiplier = exact_quotient(pivot, denominator) # calculate p_j/s (as exact quotient)
        tail = [multiplier * factor_integer(v) for v in column[1]] # tail = [p_j L_{j+1,j}, p_j L_{j+2,j},...]
        # construct rows of $M$
        for k, left in enumerate(tail):
            row = rows[j + k + 1]
            for i, right in enumerate(tail[k:]):
                row[i] = exact_quotient(previous * row[i] + left * right, pivot)
        rows[j] = [pivot, *tail]
    scale = int(scale)
    return [Q(int(rows[i][j-i]), scale) for j in range(size) for i in range(j+1)] # returns exact quotients for entries of $M$

# cacluates polynomial s$v(Z)^T M v(Z)$
def checked_gram(directory, name, monomials):
    """Expand the Gram form determined by its factors in the given basis."""
    entries = iter(unpack_factor(read_factor(directory, name), len(monomials))) # loads and constructs $M$
    polynomial = {}
    # cacluates polynomial
    for j, right in enumerate(monomials):
        for i in range(j+1):
            value = next(entries)
            if value:
                add_term(polynomial, add_powers(monomials[i], right), value if i == j else 2*value)
    return polynomial


##################################################
# validation check: \alpha \leq (2m-1) (n - 3/2) #
##################################################
def check_exponent_cap(m, interval, alpha):
    for n in interval:
        require(0 < alpha(n) <= (2 * m - 1) * (n - Q(3, 2)), f"Exponent bound fails at n={n}")


# Evaluates Bernstein interpolation with "controls" = coefficients
def bernstein_value(controls, t):
    degree = len(controls) - 1
    weights = (comb(degree, j) * t**j * (1 - t)**(degree - j) for j in range(degree + 1))
    return combine(controls, weights)


# read and validate the correction polynomial $U_j$ and stores it as a polynomial
def read_nodal_shift(terms, m):
    """Read U_j in Z_1,...,Z_{m+3}; leave one slot for D_0 to differentiate."""
    require(isinstance(terms, list), "Expected a list of shift monomials")
    poly = {}
    for term in terms:
        require(isinstance(term, list) and len(term) == 2, "Expected a shift monomial and coefficient")
        powers, coefficient = term
        # check that exponents are non-negative and that total number is correct (recall: U_j = U_j(Z_1,\dots,Z_{m+3}))
        require(isinstance(powers, list) and len(powers) == m + 3
                and all(type(e) is int and e >= 0 for e in powers),
                "Invalid shift exponents")
        # check weight w = 2m+3
        require(sum(j * e for j, e in enumerate(powers, 1)) == 2*m + 3,
                "Incorrect differential weight for shift monomial")
        # check form of coefficient and store as fraction
        require(isinstance(coefficient, str) and fullmatch(r"-?[0-9]+(?:/[1-9][0-9]*)?", coefficient),
                "Expected a rational string for shift coefficient")
        value = Q(coefficient)
        key = (*powers, 0)
        require(value != 0 and key not in poly, "Zero or repeated shift monomial")
        # define polynomial
        poly[key] = value
    return poly

# builds $g_{r,\alpha,f}$ from f ("density")
# see Lemma 3.4 and its proof for the formulas used here
def wave_production(density, m, r):
    """Compute minus the first variation in Z = J(h^(1/r)), with alpha = 2m/r.

    T = -h_t/h^(n+1), Y_j = -(Z_j)_t/h^n. The recurrence for Y follows
    by differentiating Z_(j+1) = d_x Z_j + j Z_1 Z_j in time.
    """
    order = m
    length = order + 4
    third = {(1,) + (0,) * (length - 1): r} # \xi_1 = r Z_1
    # use shifts to obtain $\xi_3$
    for j in (1, 2):
        third = shift(third, r - j)
    velocity = shift(third, r) # computes T_0

    # construct the Y_j
    variations = [combine([shift(velocity, -1)], [1 / r])] # computes Y_1
    # compute the $Y_j$ iteratively
    for j in range(1, order):
        zj = {(0,) * (j - 1) + (1,) + (0,) * (length - j): 1}
        variations.append(combine([shift(variations[-1], -1),
                                   multiply(variations[0], zj)], [1, j]))

    # combutes $g$ with given $Y_j$
    result = combine([multiply(density, velocity)], [2 * m / r]) # (2m/r) f T_0
    # computes \sum_{j} (\partial_j f) Y_j
    for powers, coefficient in density.items():
        for j, exponent in enumerate(powers[:order]):
            if exponent:
                lower = list(powers)
                lower[j] -= 1
                for term, value in variations[j].items():
                    add_term(result, add_powers(lower, term), coefficient * exponent * value)
    return result


#################################################
# Main verification method:                     #
#   returns verfied interval                    #
#################################################
def verify_power(record, directory):
    m = record["m"]
    require(type(m) is int and m >= 3, "Invalid polynomial family order") # require order at least 3
    require(record["kind"] == "wave_reference" and Q(record["s"]) == 0
            and Q(record["r_ref"]) == 1, "Expected the travelling-wave family")
    a, b = Q(record["nleft"]), Q(record["nright"]) # interval endpoints
    kappa = Q(record["kappa_v"])
    require(Q(9, 4) < min(a, b) < max(a, b) < 3 and kappa > 0, "Invalid family parameters")# checks that interval is between 9/4 and 3
    check_exponent_cap(m, (a, b), lambda n: 2 * m * n / 3) # Check 1: $\alpha$-admissibility

    length = m + 4
    factors = record.get("LDL")
    # check if there are 5 matrices (one for the entropy equation and four for the production equation)
    require("B" not in record and "G" not in record
            and isinstance(factors, list) and len(factors) == 5,
            "Expected just the five Gram factor references")
    density = checked_gram(directory, factors[0], basis(m, length)) # build v_m^T A_Z v_m; Note: this also checked positive definiteness!
    add_term(density, (2 * m,) + (0,) * (length - 1), kappa) # cacluate density $f = v_m^T A_Z v_m + k Z_1^{2m}$
    # address the kernel direction (i.e. remove Z_1^8)
    reduced_basis = basis(m + 2, length)[1:]
    controls = [checked_gram(directory, name, reduced_basis) for name in factors[1:]] # builds $u_{m+2}^T B_i u_{m+2}; Note: this also checked positive definiteness!
    nodes = record.get("U_nodes")
    require(isinstance(nodes, list) and len(nodes) == 4, "Expected four nodal shift polynomials")
    # iterates over the nodes
    for j, terms in enumerate(nodes):
        t = Q(j, 3) # intermediate parametrisation points for the nodes
        r = (1 - t) * 3 / a + t * 3 / b # r-values at the nodes
        production = wave_production(density, m, r) # g at node
        correction = read_nodal_shift(terms, m) # shift at node
        shifted = combine([production, shift(correction, 0)], [1, 1]) # cacluate shifted production

        # Check 2: verify equality in the production equation at node
        require(shifted == bernstein_value(controls, t),
                f"Shifted production identity fails for m={m}, n in [{a}, {b}], t={t}")
    return min(a, b), max(a, b) # return valid interval


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    # optional command to load data from a different path
    parser.add_argument("--data", type=Path,
                        default=Path(__file__).resolve().parent / "entropy_data" / "polynomial",
                        help="directory containing families.json, coefficients/ and factors/")
    directory = parser.parse_args().data
    # opens the family list
    with (directory / "families.json").open(encoding="utf-8") as stream:
        cover = json.load(stream) # list with (order, left interval boundary, right interval boundary)
    expected = {}
    for m, left, right in cover:
        require(type(m) is int and m >= 3, "Invalid order in cover") # require at least order 3
        bounds = Q(left), Q(right) # converts endpoints to rationals
        bounds_at_order = expected.setdefault(m, set())
        require(bounds[0] < bounds[1] and bounds not in bounds_at_order,
                "Repeated or invalid interval in cover") # check interval
        bounds_at_order.add(bounds)
    require(expected and {p.name for p in (directory / "coefficients").glob("order_*.json.gz")}
            == {f"order_{m:02}.json.gz" for m in expected}, "Entropy data files differ from family list")
    intervals = []
    # iteration over the families and verification
    for m, bounds in sorted(expected.items()):
        path = directory / "coefficients" / f"order_{m:02}.json.gz"
        # read all data from the current family
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            data = json.load(stream, parse_float=Q)
        records = data["certificates"]
        require(data["m"] == m and len(records) == len(bounds)
                and all(r["m"] == m for r in records), f"Unexpected families in {path.name}")
        for i, record in enumerate(records, 1):
            print(f"Checking order {m}, family {i}.", flush=True)
            #################################
            interval = verify_power(record, directory) ## This is the call to verify this family
            #################################
            require(interval in bounds, f"Unlisted or repeated interval in {path.name}")
            bounds.remove(interval)
            intervals.append(interval) # append verified interval to the list of verified intervals
            print(f"Verified [{interval[0]}, {interval[1]}].", flush=True)

    ordered = sorted(intervals)
    left, right = ordered[0]
    for a, b in ordered[1:]:
        require(a <= right, f"Gap between {right} and {a}")
        right = max(right, b)
    require((left, right) == (Q(87, 38), Q(2999, 1000)), "Unexpected union of intervals")
    print(f"Verified {len(intervals)} families. Exact union: [{left}, {right}].")


if __name__ == "__main__":
    main()
