"""
hp_check.py -- extended-precision (Python decimal, 40 digits) solution of the
FDM4-INS-TIP system, used to separate discretisation error from round-off.

The matrix, right-hand side and exact solutions are all formed in 40-digit
arithmetic, so |Theta_h^(40) - Theta(X_i)| is the pure discretisation error and
|Theta_h^(double) - Theta_h^(40)| is the round-off committed in double precision.
Standard library only (plus fdm4_ins_tip for the stencil coefficients).
"""
from decimal import Decimal as D, getcontext
from fdm4_ins_tip import fdm4_rows, KL

getcontext().prec = 40
ONE = D(1)


def dcosh(x):
    return (x.exp() + (-x).exp()) / 2


def dsinh(x):
    return (x.exp() - (-x).exp()) / 2


def dcos(x):
    # Taylor series; argument reduction is unnecessary for |x| <= 3.
    s, t, k = D(0), ONE, 0
    while True:
        s += t
        t = -t * x * x / ((2 * k + 1) * (2 * k + 2))
        k += 1
        if abs(t) < D(10) ** -45:
            return s


def dsin(x):
    s, t, k = D(0), x, 0
    while True:
        s += t
        t = -t * x * x / ((2 * k + 2) * (2 * k + 3))
        k += 1
        if abs(t) < D(10) ** -45:
            return s


def case_hp(name, M):
    """40-digit versions of the benchmark Cases I-IV of fdm4_ins_tip.case."""
    M = D(str(M))
    cM = dcosh(M)
    base = lambda X: dcosh(M * (ONE - X)) / cM
    if name == "I":
        return (lambda X: D(0)), base
    if name == "II":
        Q = D("0.5")
        return (lambda X: Q), (lambda X: (ONE - Q / M**2) * base(X) + Q / M**2)
    if name == "III":
        return ((lambda X: X),
                lambda X: base(X) + (X - dsinh(M * X) / (M * cM)) / M**2)
    if name == "IV":
        w = D(3)
        th = lambda X: (2 + dcos(w * X) + w * dsin(w) * X) / 3
        return (lambda X: w * w * dcos(w * X) / 3 + M * M * th(X)), th
    raise ValueError(name)


def solve_hp(M, N, name):
    """Return (Theta_h in 40 digits on nodes 0..N-1, exact Theta on nodes)."""
    S, ex = case_hp(name, M)
    h = ONE / (N - 1)
    X = [i * h for i in range(N)]
    Md = D(str(M))
    mu12 = 12 * Md * Md * h * h
    n = N - 1
    rows, rhs = [], []
    for node, coeffs in fdm4_rows(0.0, N):      # M = 0: integer coefficients
        row = {}
        b = D(0)
        for c, a in coeffs.items():
            a = D(int(a))
            if c == node and node <= n - 1:     # add -12 M^2 h^2 exactly
                a = a - mu12
            if c == 0:
                b -= a * ONE                    # prescribed Theta_0 = 1
            else:
                row[c - 1] = a
        if node <= n - 1:
            b += -12 * h * h * S(X[node])
        rows.append(row)
        rhs.append(b)
    m = len(rows)
    # Gaussian elimination with partial pivoting, band-limited.
    for k in range(m):
        cand = range(k, min(m, k + KL + 1))
        p = max(cand, key=lambda r: abs(rows[r].get(k, D(0))))
        rows[k], rows[p] = rows[p], rows[k]
        rhs[k], rhs[p] = rhs[p], rhs[k]
        piv = rows[k][k]
        for r in range(k + 1, min(m, k + KL + 1)):
            f = rows[r].get(k)
            if f is None or f == 0:
                continue
            f = f / piv
            for c, a in rows[k].items():
                rows[r][c] = rows[r].get(c, D(0)) - f * a
            rows[r].pop(k, None)
            rhs[r] -= f * rhs[k]
    x = [D(0)] * m
    for k in range(m - 1, -1, -1):
        s = rhs[k]
        for c, a in rows[k].items():
            if c > k:
                s -= a * x[c]
        x[k] = s / rows[k][k]
    th = [ONE] + x
    return th, [ex(Xi) for Xi in X]


def solve_fdm2_hp(M, N, name):
    """40-digit solve of the FDM2 system (tridiagonal; Thomas algorithm).

    Same rows as fdm4_ins_tip.assemble_fdm2.  The matrix is diagonally
    dominant, so elimination without pivoting is stable.  Returns
    (Theta_h on nodes 0..N-1, exact Theta on nodes), both in 40 digits.
    """
    S, ex = case_hp(name, M)
    h = ONE / (N - 1)
    Md = D(str(M))
    m = N - 1
    diag = -(2 + Md * Md * h * h)
    sub = [ONE] * m                       # A[r, r-1]
    sub[m - 1] = D(2)                     # ghost-node tip row
    rhs = [-h * h * S((r + 1) * h) for r in range(m)]
    rhs[0] -= ONE                         # Theta_0 = 1
    c = [D(0)] * m                        # modified super-diagonal
    d = [D(0)] * m
    c[0] = ONE / diag
    d[0] = rhs[0] / diag
    for r in range(1, m):
        den = diag - sub[r] * c[r - 1]
        c[r] = ONE / den if r < m - 1 else D(0)
        d[r] = (rhs[r] - sub[r] * d[r - 1]) / den
    x = [D(0)] * m
    x[m - 1] = d[m - 1]
    for r in range(m - 2, -1, -1):
        x[r] = d[r] - c[r] * x[r + 1]
    th = [ONE] + x
    return th, [ex(i * h) for i in range(N)]


def fdm2_error_hp(M, N, name):
    """Max-norm discretisation error of FDM2 from the 40-digit solve."""
    th, ex = solve_fdm2_hp(M, N, name)
    return max(abs(float(a - b)) for a, b in zip(th, ex))


def equal_accuracy_N(M, name, target):
    """Smallest N for which the 40-digit FDM2 error is <= target (bisection).

    The FDM2 discretisation error decreases monotonically in N, so bisection
    on the 40-digit error is reliable; on the double-precision error it is not,
    because round-off dominates near N = 10^4.
    """
    lo, hi = 3, 3
    while fdm2_error_hp(M, hi, name) > target:
        lo, hi = hi, 2 * hi
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if fdm2_error_hp(M, mid, name) <= target:
            hi = mid
        else:
            lo = mid
    return hi


if __name__ == "__main__":
    # Discretisation error of Case I, M = 1.5 (compare with Table 6).
    for N in (161, 321):
        th, ex = solve_hp(1.5, N, "I")
        print(N, "%.2e" % max(abs(float(a - b)) for a, b in zip(th, ex)))
