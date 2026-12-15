# Mathematical objects and their storage

This document describes the data in `entropy_data/`, starting from the
mathematical objects and explaining how to reconstruct them from the files.
It describes the supplied data and the conventions used by
[`verify_polynomial.py`](verify_polynomial.py) and
[`verify_angular.py`](verify_angular.py). The verification commands are in
[`README.md`](README.md).

There are two collections of certificates:

- **Polynomial families:** seven families of entropy densities, represented by
  rational Gram matrices and sparse correction polynomials. Positive definite
  matrices are stored through exact $LDL^T$ factorizations.
- **Angular family:** one order-four, weight-eight entropy family, represented
  by coefficient tables and matrices whose entries are polynomials in three
  angular variables. Scalar factors of those matrices have positivity
  certificates stored as binary subdivision trees.

All indices used to address JSON lists in this document start at zero.
Mathematical variables such as $Z_1$ retain their usual one-based subscripts.
The order of JSON object keys has no mathematical meaning; the order of matrix
rows, matrix columns, controls, nodes, and tree characters does.

## 1. Object-to-file map

| Mathematical object | Location | Stored representation |
|---|---|---|
| Cover of the polynomial mobility interval | `polynomial/families.json` | List of triples `[m, nleft, nright]` |
| Polynomial entropy family and four correction polynomials | `polynomial/coefficients/order_MM.json.gz` | Family records, sparse monomial lists, references to five matrix factor files |
| Rational energy or production Gram matrix | `polynomial/factors/*.json.gz` | Columns of a unit lower triangular $L$ and the diagonal of $D$ |
| Angular entropy and correction coefficients at three mobility nodes | `angular/coefficients/n-left.json`, `n-mid.json`, `n-right.json` | Grouped sparse coefficient records |
| Angular energy and production matrices and their factorizations | `angular/matrices.json.gz` | Full arrays of polynomial entries, plus scalar polynomial factors |
| Covering proof for one scalar angular positivity assertion | `angular/subdivisions/*.json.gz` | Preorder binary tree, tensor shape, optional local certificate, statistics |

Paths in the table are relative to `entropy_data/`. The supplied mathematical
data consists of **63 JSON documents**:

```text
entropy_data/
├── polynomial/
│   ├── families.json                  # 1 interval-cover document
│   ├── coefficients/
│   │   └── order_{07,09,11,13,15}.json.gz  # 5 documents, 7 families
│   └── factors/
│       ├── mMM_LEFT_RIGHT_energy.json.gz
│       └── mMM_LEFT_RIGHT_production_{0,1,2,3}.json.gz
│                                      # 35 factor documents in total
└── angular/
    ├── coefficients/
    │   ├── n-left.json
    │   ├── n-mid.json
    │   └── n-right.json
    ├── matrices.json.gz
    └── subdivisions/
        ├── {concave,convex}-energy.json.gz
        ├── {concave,convex}-{0,1,2,3}-diagonal.json.gz
        └── {concave,convex}-{0,1,2,3}-determinant.json.gz
                                       # 18 tree documents in total
```

Braces above denote filename alternatives, not literal characters. Any
`.DS_Store` files are filesystem metadata and have no mathematical role.

### Compression and exact numbers

A `.json.gz` file is one ordinary JSON document compressed with gzip. There is
no additional binary matrix format inside it. Uncompressed `.json` files use
the same JSON conventions.

| Value | Encoding | Example / interpretation |
|---|---|---|
| Rational coefficient or interval endpoint | Decimal rational **string** | `"-7/12"`, `"2"`, `"1874/625"` |
| Monomial exponent, order, index, dimension | JSON integer | `3`, `[2, 0, 4]` |
| Integer inside a polynomial-family $LDL^T$ factor file | Signed lowercase **hexadecimal string**, without `0x` | `"a"` means $10$; `"10"` means $16$; `"-f"` means $-15$ |
| Missing local tree certificate | JSON `null` | `"local": null` |
| Tree search timing | JSON floating-point number in `statistics` | Informational; not an exact mathematical input |

Use arbitrary-precision integers and exact fractions to decode mathematical
values. In particular, the hexadecimal convention applies to **all integer
strings inside polynomial factor files**, even strings containing only digits.
It does not apply to angular matrices or ordinary rational coefficients.

## 2. Sparse polynomials and monomial bases

### 2.1 Sparse monomial lists

A sparse polynomial stores only its nonzero terms. In the two places where a
plain term list is used—polynomial-family `U_nodes` and angular matrix entries—
each term is

```text
[exponent_vector, rational_coefficient_string]
```

For variables $(x_1,\ldots,x_k)$, the term `[[e1, ..., ek], "a/b"]`
represents

$$
\frac{a}{b}x_1^{e_1}\cdots x_k^{e_k}.
$$

An absent exponent vector has coefficient zero. An empty term list `[]`
represents the zero polynomial. The all-zero exponent vector represents a
constant. Term order is immaterial, but repeated exponent vectors and explicit
zero coefficients are rejected by the readers for these term lists.

For example, this illustrative angular polynomial is
$\frac32\theta_1^2\theta_3-\frac57\theta_2$:

```json
[
  [[2, 0, 1], "3/2"],
  [[0, 1, 0], "-5/7"]
]
```

Angular coefficient tables use a richer record with named fields, described
in Section 4.2, because a term also belongs to an entropy or correction group.

### 2.2 Weighted monomial bases for the polynomial families

For a family of order $m$, the variables are the transformed derivatives

$$
Z_1=\frac n3\frac{h_x}{h},\qquad
Z_{j+1}=\partial_x Z_j+jZ_1Z_j.
$$

The differential weight of $Z_j$ is $j$. Thus the monomial
$Z^e=\prod_j Z_j^{e_j}$ has weight $\sum_j j e_j$.
The weight-$w$ basis contains every monomial of weight $w$ in
$Z_1,\ldots,Z_w$.

**These basis lists are not stored in the JSON files.** The matrix row and
column order is defined by `partitions()` and `basis()` in the polynomial
verifier. The recursive ordering first increases the exponent of the
highest-index variable, then uses the same ordering on the remaining weight.
For example, weight four has the ordered basis

$$
(Z_1^4,\ Z_1^2Z_2,\ Z_2^2,\ Z_1Z_3,\ Z_4).
$$

The following reproduces the ordering:

```python
def partitions(weight, order):
    if order == 0:
        return [()] if weight == 0 else []
    return [p + (e,)
            for e in range(weight // order + 1)
            for p in partitions(weight - e * order, order - 1)]

def basis(weight, length):
    return [p + (0,) * (length - weight)
            for p in partitions(weight, weight)]
```

The verifier uses exponent tuples of length $m+4$ for calculations. Appended
zeros reserve coordinates for differentiation; they do not add monomials to
the basis.

## 3. Polynomial entropy families: matrices, corrections, and intervals

### 3.1 The mathematical objects in one family

Let $v_m$ be the column vector of weight-$m$ monomials in the order above.
The stored data determines an entropy density polynomial

$$
F_m(Z)=\kappa_v Z_1^{2m}+v_m(Z)^T G v_m(Z),
\qquad \kappa_v>0.
$$

The associated exponent is $\alpha(n)=2mn/3$. The energy Gram matrix $G$ is
positive definite. It is not stored as a dense matrix or as an expanded list
of coefficients of $F_m$.

Let $w_{m+2}$ contain the weight-$(m+2)$ monomials with the **first monomial
$Z_1^{m+2}$ removed**. Four positive definite Gram matrices
$C_0,C_1,C_2,C_3$ define the shifted production through cubic Bernstein
interpolation:

$$
C(t)=\sum_{i=0}^3\binom3i(1-t)^{3-i}t^i C_i,
\qquad
w_{m+2}^T C(t)w_{m+2}.
$$

The parameter here is affine in $r=3/n$:

$$
r(t)=(1-t)\frac3{n_{\mathrm{left}}}
       +t\frac3{n_{\mathrm{right}}},\qquad n(t)=\frac3{r(t)}.
$$

In particular, $n$ itself is generally **not affine in $t$** for these
polynomial families. This differs from the angular-family parameterization.

The four correction polynomials $U_j$ are values at
$t=0,1/3,2/3,1$. They are nodal values, whereas the matrices $C_i$ are
Bernstein controls. A production control with index 1 or 2 is not, in general,
the production matrix evaluated at the corresponding node.

### 3.2 Interval cover and family records

`polynomial/families.json` is a top-level list. Each element is
`[m, "nleft", "nright"]`. Its seven entries are:

| Order $m$ | Left endpoint | Right endpoint | Coefficient file |
|---:|---|---|---|
| 15 | `87/38` | `231/100` | `order_15.json.gz` |
| 11 | `189/82` | `47/20` | `order_11.json.gz` |
| 7 | `117/50` | `509/200` | `order_07.json.gz` |
| 9 | `51/22` | `1131/400` | `order_09.json.gz` |
| 11 | `1131/400` | `149/50` | `order_11.json.gz` |
| 13 | `11551/4000` | `11961/4000` | `order_13.json.gz` |
| 15 | `11961/4000` | `2999/1000` | `order_15.json.gz` |

These intervals overlap or touch, and their union is
$[87/38,2999/1000]$. Consequently, an order does not uniquely identify a
family: orders 11 and 15 each have two interval records.

Each `coefficients/order_MM.json.gz` document has the form

```text
{
  "m": integer,
  "certificates": [family_record, ...]
}
```

A family record contains:

| Field | Type | Meaning |
|---|---|---|
| `kind` | String | `"wave_reference"`, the family type supported here |
| `m` | Integer | Order; agrees with the containing document and filename |
| `nleft`, `nright` | Rational strings | Mobility interval endpoints |
| `s` | Rational string | Fixed family parameter `"0"`; unrelated to the angular interpolation parameter |
| `r_ref` | Rational string | Fixed reference parameter `"1"` |
| `kappa_v` | Rational string | Positive coefficient of $Z_1^{2m}$ outside the energy Gram form |
| `U_nodes` | List of four sparse polynomials | Correction values at $t=j/3$, in increasing $j$ |
| `LDL` | List of five relative paths | Energy matrix factor file, then production control factor files 0 through 3 |

The references in `LDL` are relative to `entropy_data/polynomial/`, **not** to
the containing `coefficients/` directory. For example:

```json
[
  "factors/m07_117-50_509-200_energy.json.gz",
  "factors/m07_117-50_509-200_production_0.json.gz",
  "factors/m07_117-50_509-200_production_1.json.gz",
  "factors/m07_117-50_509-200_production_2.json.gz",
  "factors/m07_117-50_509-200_production_3.json.gz"
]
```

Filename stems encode the order and endpoints, with `/` replaced by `-`.
The record values and the ordered `LDL` references establish the mathematical
association; a factor file itself contains no order, interval, or basis label.

### 3.3 Correction polynomials in `U_nodes`

`U_nodes[j]` is a sparse polynomial in
$(Z_1,\ldots,Z_{m+3})$. Each stored exponent vector has **length $m+3$**,
and each monomial has weight $2m+3$.

For example, the first term of `U_nodes[0]` in the order-seven file is

```json
[[0, 0, 0, 0, 0, 0, 0, 1, 1, 0], "653779717739447/62500000000000000000000"]
```

This is the coefficient of $Z_8Z_9$, whose weight is $17=2\cdot7+3$.
The reader appends one zero exponent to obtain length $m+4$ before applying
the derivative correction

$$
\mathcal D_b P=bZ_1P+\sum_j Z_{j+1}\partial_{Z_j}P.
$$

At node $j$, the verifier adds $\mathcal D_0U_j$ to the computed production
and compares it with the Bernstein combination of the four Gram forms.
The correction polynomial between nodes is determined by cubic interpolation;
its interpolation coefficients are not stored separately.

| Order $m$ | Energy matrix size | Each production matrix size | Terms in each $U_j$ | Stored exponent length |
|---:|---:|---:|---:|---:|
| 7 | $15\times15$ | $29\times29$ | 265 | 10 |
| 9 | $30\times30$ | $55\times55$ | 723 | 12 |
| 11 | $56\times56$ | $100\times100$ | 1,817 | 14 |
| 13 | $101\times101$ | $175\times175$ | 4,289 | 16 |
| 15 | $176\times176$ | $296\times296$ | 9,632 | 18 |

The dimensions are the partition counts $p(m)$ and $p(m+2)-1$.
The table gives the actual term counts in each supplied node; both families
at a shared order have the same counts, but different coefficients.

### 3.4 Rational matrices stored through $LDL^T$

Each polynomial factor file contains exactly two top-level fields:

```text
{
  "L": [[s_0, [a_00, a_01, ...]], ..., ["1", []]],
  "D": {
    "denominator": q,
    "pivots": [[b_0, c_0], ..., [b_(N-1), c_(N-1)]]
  }
}
```

Every symbol denoting an integer in this schematic is stored as a
hexadecimal string. The decoded object is

$$
M=LDL^T.
$$

**The `L` list stores columns below the diagonal**, rather than rows.
For column $j$:

- `L[j][0]` is a positive common denominator $s_j$.
- `L[j][1]` has $N-j-1$ integer numerators in increasing row order.
- Its element $k$ represents $L_{j+1+k,j}=a_{jk}/s_j$.
- $L_{jj}=1$ and $L_{ij}=0$ for $i<j$ are implicit.
- The final column is `["1", []]`.

The diagonal is encoded by a positive integer $q$ and positive pairs
$(b_j,c_j)$:

$$
D_{jj}=\frac{b_j}{q\,c_j}.
$$

Both `L` and `D.pivots` have length $N$. The matrix dimension is inferred
from these lengths and checked against the required monomial basis.
No permutation matrix is stored or applied. The positivity of the diagonal
entries and the unit triangular structure of $L$ establish positive
definiteness.

For illustration, this small factor document uses the same conventions
(it is not one of the supplied certificates):

```json
{
  "L": [["2", ["1"]], ["1", []]],
  "D": {"denominator": "2", "pivots": [["6", "1"], ["5", "2"]]}
}
```

It represents

$$
L=\begin{pmatrix}1&0\\1/2&1\end{pmatrix},\quad
D=\operatorname{diag}(3,5/4),\quad
M=\begin{pmatrix}3&3/2\\3/2&2\end{pmatrix}.
$$

The actual reader reconstructs $M$ by reversing fraction-free elimination.
Writing $p_{-1}=1$, it obtains the leading minors of $qM$ from
$p_j=p_{j-1}b_j/c_j$ and checks every required integer division for
exactness. Thus the stored factor data must satisfy these divisibility
conditions as well as the rational factorization interpretation above.

`unpack_factor()` returns a **runtime** packed upper triangle in the order

```text
M[0,0], M[0,1], M[1,1], M[0,2], M[1,2], M[2,2], ...
```

This is column-by-column upper-triangle order. It is not the on-disk format.
When expanding a Gram form, off-diagonal entries contribute twice:
$v^TMv=\sum_iM_{ii}v_i^2+2\sum_{i<j}M_{ij}v_iv_j$.

## 4. Angular entropy: coefficient functions and polynomial matrices

### 4.1 Angular coordinates and the mobility interval

The angular variables are $(\theta_1,\theta_2,\theta_3)$, with surface

$$
\Sigma=\{\theta_1^{12}+\theta_2^6+\theta_3^4=1\}.
$$

The weighted radial coordinate satisfies
$\rho^{12}=\xi_1^{12}+\xi_2^6+\xi_3^4$, and
$\theta_j=\xi_j/\rho^j$ for $j=1,2,3$.
Write $\eta_j=\xi_j/\rho^j$ for the higher normalized variables used by
the matrix bases. At $\rho=1$, these normalized variables coincide with
their corresponding $\xi_j$.

Reflection allows restriction to $\theta_1\ge0$. There are two closed
surface regions:

| Region key | Sign restriction | Root box for subdivision |
|---|---|---|
| `concave` | $\theta_2\le0$ | $[0,1]\times[-1,0]\times[-1,1]$ |
| `convex` | $\theta_2\ge0$ | $[0,1]\times[0,1]\times[-1,1]$ |

The shared boundary $\theta_2=0$ belongs to both regions.
The angular mobility parameter is

$$
n(s)=(1-s)\frac{1874}{625}+s\frac72,\qquad 0\le s\le1.
$$

Unlike the polynomial-family parameter $t$, this $s$ is affine in $n$.

### 4.2 Entropy and correction coefficient tables

The three uncompressed coefficient files correspond to nodal values:

| File in `angular/coefficients/` | $s$ | $n(s)$ |
|---|---:|---|
| `n-left.json` | $0$ | $1874/625$ |
| `n-mid.json` | $1/2$ | $8123/2500$ |
| `n-right.json` | $1$ | $7/2$ |

Each contains exactly `{"coefficients": [record, ...]}`. Each record has
four fields, as illustrated by an actual record from `n-left.json`:

```json
{
  "group": "b",
  "higher_indices": [],
  "powers": [0, 0, 2],
  "value": "70639971/500000000"
}
```

`powers` is always the exponent triple of
$(\theta_1,\theta_2,\theta_3)$; `value` is an exact rational string.
`group` and `higher_indices` specify what this angular monomial multiplies.
The unique key of a coefficient is the combination
`(group, higher_indices, powers)`, so the same exponent triple may occur in
different groups.

To interpret the groups before radial normalization, define

$$
H_w(i,j,k)=\xi_1^i\xi_2^j\xi_3^k\rho^{w-i-2j-3k},
\qquad (Y_0,Y_1,Y_2)=(1,\xi_4,\xi_5),
\qquad (\omega_0,\omega_1,\omega_2)=(0,4,5).
$$

| `group` | `higher_indices` | Contribution of a record with coefficient $c$ and powers $(i,j,k)$ | Records per file |
|---|---|---|---:|
| `b` | `[]` | $cH_8(i,j,k)$ to the entropy | 31 |
| `coerce` | `[]` | $cH_7(i,j,k)$ to the coercivity correction flux | 28 |
| `f` | `[a]`, $a\in\{0,1,2\}$ | $cH_{11-\omega_a}(i,j,k)Y_a$ to the production correction flux | 115 |
| `fplus` | `[a]`, $a\in\{0,1,2\}$ | Same form as `f`, included only on the convex side | 30 |
| `q` | `[a,b]`, $1\le a\le b\le2$ | $cH_{11-\omega_a-\omega_b}(i,j,k)Y_aY_b$ to the production correction flux | 5 |

In particular, `higher_indices: [0]` means multiplication by $1$; it does
not refer to a variable $\xi_0$. An index 1 means $\xi_4$, and an index 2
means $\xi_5$. These indices are unrelated to the Bernstein-control indices.
A `q` record with `[1, 2]` contributes the displayed product directly, with
no implicit factor of two.

Each table has **209 records**, all with nonzero values in the supplied
files. Missing keys are treated as zero when interpolating tables. Unlike
the matrix-entry reader, the coefficient-table reader does not reject an
explicit zero value. Record order is immaterial, and duplicate complete keys
are rejected.

The `b` coefficients define the entire angular function $b(\theta)$ in

$$
F(\xi)=\xi_4^2+\rho^8b(\theta).
$$

The leading $\xi_4^2$ term is supplied by the verifier, not by a coefficient
record. The production flux also includes the fixed term
$-6\xi_3\xi_4^2$, which is not stored in the tables. The `coerce` terms
define a flux $R$ used in
$F-\frac1{100}\xi_1^8+\delta_8R$, where $\delta_8$ is the verifier's
weighted derivative operator. The constant $1/100$ is fixed in the verifier.

The homogeneous extension may have negative powers of $\rho$. Those powers
are computed from the weight; they are not extra entries in `powers`.
Differentiation includes the dependence of $\rho$ on the first three jet
variables and takes place before setting $\rho=1$.

Additional structural conditions checked by the verifier include:

- `b` has $i+k$ even, and `coerce` has $i+k$ odd.
- `f`, `fplus`, and `q` have $i+k+$ (weight of their higher factors) odd.
- `fplus` terms have $j\ge2$.
- `q` terms have $k=0$ and zero radial exponent after the weight is assigned.

The `b` and `coerce` coefficients agree across all three tables. Production
correction coefficients are interpolated quadratically. For a coefficient
with values $c_L,c_M,c_R$, the interpolated coefficient is

$$
c(s)=(1-s)(1-2s)c_L+4s(1-s)c_M+s(2s-1)c_R.
$$

Thus `n-mid.json` holds a value at $s=1/2$, not a Bernstein control.

### 4.3 Polynomial entries and matrix layout

`angular/matrices.json.gz` has exactly these top-level fields:

```text
{
  "format": "angular-factorized-standard-basis-v1",
  "basis": ["1", "eta4", "eta5", "eta6"],
  "interval": ["1874/625", "7/2"],
  "energy": {"concave": energy_record, "convex": energy_record},
  "production": {
    "concave": [control_0, control_1, control_2, control_3],
    "convex":  [control_0, control_1, control_2, control_3]
  }
}
```

Every matrix is a full list of rows, and every entry is a sparse polynomial
in $(\theta_1,\theta_2,\theta_3)$ as in Section 2.1. Consequently,

```text
record["matrix"][row][column][term_index]
    == [exponent_triple, rational_string]
```

The entry `[]` is zero, and `[[[0, 0, 0], "1"]]` is one. Both triangles
of each symmetric matrix are stored explicitly and checked for equality.
Factor matrices also store all entries, including zero entries as empty
lists. They do not use the hexadecimal column format of Section 3.4.
In a quadratic form $y^TMy$, an off-diagonal matrix entry contributes
$2M_{ij}y_i y_j$ for $i<j$, because both symmetric entries occur in the sum.

### 4.4 Energy matrix and its scalar factor

For each region, the energy record contains exactly:

| Field | Object | Storage |
|---|---|---|
| `matrix` | Symmetric matrix $A(\theta)$ | $2\times2$ array of polynomial entries |
| `factor` | Matrix $V(\theta)$ | $2\times2$ array of polynomial entries |
| `diagonal` | Scalar polynomial $E(\theta)$ | One sparse polynomial |

The energy/coercivity quadratic form uses the basis $(1,\eta_4)$, the first
two entries of the declared production basis. The supplied identity is

$$
A=V\operatorname{diag}(E,1)V^T.
$$

Only $E$ is stored in `diagonal`; the second diagonal entry $1$ is implicit.
The two energy records are identical in the supplied matrix file, but have
separate subdivision trees because their sign regions differ.
The energy tree certifies the scalar $E$ on its surface region.
In the supplied records, $A_{11}=1$ and
$V=\left(\begin{smallmatrix}1&A_{01}\\0&1\end{smallmatrix}\right)$,
using zero-based matrix indices.

### 4.5 Production control matrices and their scalar factors

For each region, the four records in `production` are the cubic Bernstein
controls $B_0,\ldots,B_3$ for the matrix in the basis
$y=(1,\eta_4,\eta_5,\eta_6)^T$:

$$
B(s,\theta)=\sum_{i=0}^3\binom3i(1-s)^{3-i}s^iB_i(\theta),
\qquad y^TB(s,\theta)y.
$$

Each control record contains:

| Field | Object | Storage |
|---|---|---|
| `matrix` | Symmetric matrix $B_i(\theta)$ | $4\times4$ polynomial array |
| `factor` | Matrix $U_i(\theta)$ | $4\times4$ polynomial array |
| `scale` | Scalar polynomial $d_i(\theta)$ | One sparse polynomial |
| `diagonal` | Scalar polynomial $D_i(\theta)$ | One sparse polynomial |
| `positive_constants` | $[\lambda_{5,i},\lambda_{6,i}]$ | Two rational strings |

The factorization is

$$
d_iB_i=U_i\operatorname{diag}
   (D_i,1,d_i\lambda_{5,i},d_i\lambda_{6,i})U_i^T.
$$

Both constants are positive, and $\lambda_{6,i}=2$ is checked explicitly.
The factors are supplied polynomial matrices; the reader does not obtain
them by elimination. In the supplied data, $U_i$ is upper triangular with
diagonal $(1,d_i,\theta_1,1)$. No invertibility of $U_i$ is needed for
the implication from $D_i\ge0$ and $d_i>0$ to $B_i\succeq0$.

The matrix factorization identities are checked as identities of ordinary
polynomials, including at $\theta_1=0$. The agreement of the quadratic
forms with the differentiated entropy and production is checked modulo
$\theta_1^{12}+\theta_2^6+\theta_3^4-1$. These are distinct checks.

Production identities are checked at four nodes $s=0,1/3,2/3,1$, using the
quadratically interpolated coefficient tables. The cubic dependence then
determines the identity throughout the interval. These four checking nodes
are distinct from the three stored coefficient-table nodes.

## 5. Binary subdivision trees for scalar positivity

### 5.1 Which polynomial each tree certifies

Each tree file is associated with a scalar polynomial derived from the
angular matrix data. The polynomial itself is **not repeated in the tree
file**. Let `half` be `concave` or `convex`, and $i\in\{0,1,2,3\}$.

| Tree filename | Source in `matrices.json.gz` | Polynomial passed to the scalar test |
|---|---|---|
| `half-energy.json.gz` | `energy[half].diagonal` | $E$ |
| `half-i-diagonal.json.gz` | `production[half][i].scale` | $d_i$ |
| `concave-i-determinant.json.gz` | `production.concave[i].diagonal` | $D_i/\theta_3^2$ |
| `convex-i-determinant.json.gz` | `production.convex[i].diagonal` | $D_i$ |

The established filename `diagonal` therefore refers to the record's
**`scale`**, while `determinant` refers to its **`diagonal`** (after the
concave division). A file named `determinant` does not contain a stored
matrix determinant, and the verifier does not calculate matrix determinants
to obtain these scalar polynomials.

On the concave side, every term of $D_i$ is exactly divisible by
$\theta_3^2$. The verifier subtracts 2 from the third exponent of every
term and checks that no negative exponent results. Proving the quotient
positive proves $D_i\ge0$, allowing its prescribed zero at $\theta_3=0$.
On the convex side, a local certificate handles the zero at
$(\theta_1,\theta_2,\theta_3)=(1,0,0)$.

There are nine trees per region: one energy tree, four scale trees, and four
diagonal-factor trees. They certify the **original scalar polynomials**,
with the concave square-factor division just described. This collection
does not use a $\phi^\sharp$ surface representative for Bernstein tests.

### 5.2 Tree record fields

Every tree document has exactly six top-level fields:

| Field | Type | Meaning |
|---|---|---|
| `name` | String | Assertion name, equal to the filename without `.json.gz` |
| `half` | String | `"concave"` or `"convex"` |
| `shape` | Four positive integers | Shape of the root Bernstein coefficient tensor |
| `preorder` | String over `0`, `1`, `2`, `P`, `X`, `L` | Entire binary tree, one character per node |
| `local` | `null` or local certificate object | Non-null exactly for the four convex determinant trees |
| `statistics` | Object | Recorded search information; ignored by the verifier |

For example, `convex-0-determinant.json.gz` has
`name = "convex-0-determinant"`, `half = "convex"`, and
`shape = [45, 35, 39, 1]`. Its `preorder` has 157,611 characters.

No node stores explicit coordinates, child pointers, split values, or
Bernstein coefficients. These are recovered from the region, the node
characters, and the corresponding scalar polynomial.

### 5.3 Preorder encoding and recovery of boxes

The grammar is

```text
tree := P | X | L | 0 tree tree | 1 tree tree | 2 tree tree
```

The first character represents the root box from Section 4.1.
A split character is followed by the **entire lower-coordinate child
subtree**, then the **entire upper-coordinate child subtree**.

| Character | Meaning |
|---|---|
| `0` | Split the current $\theta_1$ interval at its midpoint |
| `1` | Split the current $\theta_2$ interval at its midpoint |
| `2` | Split the current $\theta_3$ interval at its midpoint |
| `P` | Leaf: all scalar Bernstein coefficients on this box must be strictly positive |
| `X` | Leaf: the box must not meet $\Sigma$ |
| `L` | Leaf: use the independently checked local quadratic-form bound |

For an interval $[a,b]$, the children use $[a,(a+b)/2]$ and
$[(a+b)/2,b]$. Both are closed, so they share their boundary and cover their
parent. All endpoints are exact dyadic rationals because the root endpoints
are integers and every split is a midpoint split.

For an illustrative **encoding example**, `0P2PX` means:

```text
split theta1
├── lower theta1 half: P
└── upper theta1 half: split theta3
    ├── lower theta3 half: P
    └── upper theta3 half: X
```

This illustrates syntax only; its leaf claims are not asserted to be valid
for any supplied polynomial. A complete parse must consume every character
and find exactly two children for every split. The root has depth zero.
For a full binary tree, the number of leaves is one more than the number of
split nodes, and the total node count is the string length.

### 5.4 Bernstein tensors and the `shape` field

For a scalar polynomial with coordinatewise degrees $(d_1,d_2,d_3)$,

```text
shape = [d1 + 1, d2 + 1, d3 + 1, 1]
```

The first three axes are Bernstein basis indices in the order
$(\theta_1,\theta_2,\theta_3)$. The final axis selects the polynomial;
it is 1 because each tree certifies one scalar polynomial.
These are coordinatewise degrees, not the total degree or differential
weight, and the shape does not describe the tree's branching.

The supplied shapes are:

| Scalar test | Shape |
|---|---|
| Energy, either region | `[19, 11, 17, 1]` |
| Concave scale, every control | `[11, 11, 25, 1]` |
| Convex scale, every control | `[11, 13, 25, 1]` |
| Concave $D_i/\theta_3^2$, every control | `[45, 31, 37, 1]` |
| Convex $D_i$, every control | `[45, 35, 39, 1]` |

The verifier derives the natural multidegree from the original scalar
polynomial and checks that the computed tensor shape equals the stored
shape. For the concave determinant test, this happens after division by
$\theta_3^2$.

At runtime, a tensor is represented by `(integer_array, denominator)`, where
the NumPy array has `dtype=object` and the denominator is a positive
arbitrary-precision integer shared by all entries. Each mathematical
coefficient is the corresponding array entry divided by that denominator.
There are no floating-point Bernstein coefficients.

Midpoint subdivision uses exact de Casteljau arithmetic. Splitting along an
axis of degree $d$ multiplies the common denominator by $2^d$; tensor shape
is unchanged. The arrays and their denominators are recomputed, **not stored
in the JSON trees**. `P` accepts only strictly positive numerators.

### 5.5 Excluded boxes and local certificates

For an `X` leaf, the verifier bounds
$\theta_1^{12}+\theta_2^6+\theta_3^4$ on the box. If the sum of the three
maxima is strictly less than 1, or the sum of the three minima is strictly
greater than 1, the box cannot intersect $\Sigma$. A coordinate interval
containing zero has minimum zero for its even power. An `X` leaf makes no
claim about the sign of the polynomial away from the surface.

An `L` leaf is allowed only for a convex determinant tree. Its `local`
object has exactly these fields:

| Field | Encoding | Meaning |
|---|---|---|
| `delta` | Rational string | Radius of the local neighborhood |
| `method` | `"allocate"` or `"radial"` | Rule for constructing a quadratic-form decomposition |
| `bounds` | Three `[lower, upper]` pairs of rational strings | Bounds for $H_{11}$, $H_{12}$, $H_{22}$, in that order |

The verifier reconstructs a symmetric $2\times2$ polynomial matrix $H$ such
that

$$
D_i(\theta)=(\theta_2,\theta_3)
H(\theta)(\theta_2,\theta_3)^T.
$$

The matrix $H$ is not stored. The selected method determines how individual
monomials are assigned to its entries. For `allocate`, a term with
$\theta_2$ exponent at least 2 is assigned to $H_{11}$ after division by
$\theta_2^2$; a term with $\theta_2$ exponent 1 is assigned to $H_{12}$
after division by $2\theta_2\theta_3$; remaining terms are assigned to
$H_{22}$ after division by $\theta_3^2$.

For `radial`, a term $c\theta_1^i\theta_2^j\theta_3^k$ is distributed
among the three entries with respective weights
$j(j-1)/T$, $jk/T$, $k(k-1)/T$, where
$T=(j+k)(j+k-1)$, after removing the corresponding quadratic monomial.
Every term must have $j+k\ge2$ for either method.

The bounds apply on

$$
1-\delta^4-\delta^6\le\theta_1\le1,
\qquad |\theta_2|,|\theta_3|\le\delta.
$$

They are recomputed from $D_i$ and compared with the stored rational strings.
If the intervals for $H_{11},H_{12},H_{22}$ are respectively
$[a_-,a_+]$, $[b_-,b_+]$, $[c_-,c_+]$, acceptance requires

$$
a_->0,\qquad c_->0,\qquad
a_-c_->\max(|b_-|,|b_+|)^2.
$$

Thus the stored bounds are checked data, unlike `statistics`.
An `L` box must have $0\le\theta_2\le\delta$ and
$|\theta_3|\le\delta$ throughout it. On $\Sigma$, these restrictions
imply the stated lower bound on $\theta_1$, even if the full box extends
farther in that coordinate.

All four supplied local certificates use `method = "allocate"` and
`delta = "1/256"`. Each corresponding tree has two `L` leaves, with boxes
$[0,1]\times[0,1/256]\times[-1/256,0]$ and
$[0,1]\times[0,1/256]\times[0,1/256]$.

### 5.6 Tree sizes and informational statistics

The following counts describe the supplied preorder strings; depth counts
edges from the root:

| Assertion name | Nodes | Maximum depth |
|---|---:|---:|
| `concave-energy` | 4,021 | 29 |
| `concave-0-diagonal` | 193 | 20 |
| `concave-0-determinant` | 101,579 | 42 |
| `concave-1-diagonal` | 25 | 6 |
| `concave-1-determinant` | 2,575 | 23 |
| `concave-2-diagonal` | 19 | 4 |
| `concave-2-determinant` | 2,145 | 22 |
| `concave-3-diagonal` | 25 | 6 |
| `concave-3-determinant` | 19,537 | 40 |
| `convex-energy` | 12,651 | 35 |
| `convex-0-diagonal` | 189 | 17 |
| `convex-0-determinant` | 157,611 | 40 |
| `convex-1-diagonal` | 23 | 5 |
| `convex-1-determinant` | 36,589 | 36 |
| `convex-2-diagonal` | 17 | 4 |
| `convex-2-determinant` | 64,143 | 38 |
| `convex-3-diagonal` | 19 | 5 |
| `convex-3-determinant` | 141,171 | 38 |

Together the trees contain **542,532 nodes**, including 133,228 `P` leaves,
138,039 `X` leaves, and 8 `L` leaves. Their maximum depth is 42.

`statistics` records search provenance such as `name`, `nodes`, `depth`,
`seconds`, `refreshes`, `representative`, `search`, `axis_rule`,
`cap_priority`, `fairness`, and the `P`, `X`, `L` counts. All supplied records
include all three leaf counts, even when zero; `axis_rule`, `cap_priority`,
and `fairness` occur only in some records. These are not instructions for
replay: the verifier
uses the supplied split string, recomputes geometric claims and positive
coefficient checks, and ignores the stored statistics. In particular,
`seconds` is not a timing guarantee for the Python verifier.

## 6. Reading the data without confusing stored and derived objects

### Minimal readers

This standard-library loader handles both compression choices. Run the
example from the repository directory:

```python
from fractions import Fraction
from pathlib import Path
import gzip
import json

def read_json(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)

def sparse_polynomial(terms):
    # For well-formed term lists; the verifier also checks their invariants.
    return {tuple(powers): Fraction(value) for powers, value in terms}

root = Path("entropy_data")
order7 = read_json(root / "polynomial/coefficients/order_07.json.gz")
family = order7["certificates"][0]
U0 = sparse_polynomial(family["U_nodes"][0])

factor = read_json(root / "polynomial" / family["LDL"][0])
q = int(factor["D"]["denominator"], 16)
D = [Fraction(int(b, 16), q * int(c, 16))
     for b, c in factor["D"]["pivots"]]

angular = read_json(root / "angular/matrices.json.gz")
A00 = sparse_polynomial(angular["energy"]["concave"]["matrix"][0][0])
E = sparse_polynomial(angular["energy"]["concave"]["diagonal"])

tree = read_json(root / "angular/subdivisions/concave-energy.json.gz")
assert len(tree["preorder"]) == 4021
```

Loading and interpreting a file does not establish the validity of its
certificate. The verifier routines add algebraic identities, positivity
checks, interval coverage, and tree replay.

### What is implicit or generated in memory

| Object | Where its definition comes from |
|---|---|
| Polynomial-family monomial bases and their order | `partitions()` and `basis()` |
| Rational Gram-matrix entries (packed upper triangle) | Reconstructed from each `L`/`D` record |
| Polynomial-family density | Energy Gram form plus `kappa_v * Z_1^(2m)` |
| Production and differentiated corrections | Verifier formulas applied to the stored density and correction data |
| Angular radial exponents | Weighted extension of each stored exponent triple |
| Fixed angular density and flux terms, coercivity constant | Verifier definitions, as described in Section 4.2 |
| Concave scalar quotient $D_i/\theta_3^2$ | Exact exponent subtraction from the stored $D_i$ |
| Root and child boxes | Region key plus the preorder path of midpoint splits |
| Bernstein coefficients and common denominators | Exact power-to-Bernstein conversion and subdivision |
| Local quadratic matrix $H$ | `local.method` applied to the stored convex $D_i$ |

Useful implementation entry points are:

| Reader / reconstruction task | Functions |
|---|---|
| Polynomial bases and sparse shifts | `basis`, `partitions`, `read_nodal_shift` in `verify_polynomial.py` |
| Polynomial matrix factors and Gram forms | `read_factor`, `unpack_factor`, `checked_gram` |
| Polynomial family association and interval cover | `verify_power`, `main` |
| Angular grouped coefficients and interpolation | `read_coefficients`, `weighted_monomial`, `interpolate_table` in `verify_angular.py` |
| Angular polynomial matrices and their identities | `read_polynomial_entry`, `read_matrices`, `build_matrices` |
| Tree-to-scalar association | `jobs`, `read_trees` |
| Tree parsing, boxes, and exact positivity replay | `checked_tree`, `bernstein_coefficients`, `replay` |
| Local certificate reconstruction | `quadratic_decomposition`, `local_bounds`, `check_local` |
