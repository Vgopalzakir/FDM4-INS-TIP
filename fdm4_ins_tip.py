"""
fdm4_ins_tip.py -- reference implementation of FDM4-INS-TIP and of the FDM2
comparator used in the article.

Fourth-order finite-difference method for the steady straight convective fin
with prescribed base temperature, insulated tip and axial source S in C^4[0,1]:

    Theta''(X) - M^2 Theta(X) + S(X) = 0,   0 < X < 1,
    Theta(0) = 1,   Theta'(1) = 0.

Grid: X_i = i*h, i = 0, ..., N-1, h = 1/(N-1), N >= 7.
Unknowns Theta_1, ..., Theta_{N-1}; Python row/column r = i - 1 holds node i.
The matrix is stored in the compact band format of scipy.linalg.solve_banded:
ab has shape (KL + KU + 1, N - 1) = (9, N - 1) and A[r, c] = ab[KU + r - c, c].

Contents
    FDM4-INS-TIP : fdm4_rows, assemble_fdm4, solve_fdm4, dense_fdm4
    FDM2         : assemble_fdm2, solve_fdm2          (second-order comparator)
    Benchmarks   : case  (Cases I-IV),  errors  (norms of eq. (7))
    Derived      : base_heat_rate  (Q_b = -Theta'(0); fin efficiency Q_b / M^2)

Tested with the package versions listed in requirements.txt.
"""
import numpy as np
from scipy.linalg import solve_banded

KL = KU = 4  # lower and upper bandwidths of the FDM4 matrix

# Stencil coefficients (unscaled rows, i.e. multiplied by 12 h^2 or 12 h).
C_INT = (-1.0, 16.0, -30.0, 16.0, -1.0)          # nodes i-2..i+2, eq. (9)
C_BASE = (10.0, -15.0, -4.0, 14.0, -6.0, 1.0)    # nodes 0..5 for i = 1, eq. (12)
C_TIP = (1.0, -6.0, 14.0, -4.0, -15.0, 10.0)     # nodes N-6..N-1 for i = N-2, eq. (13)
C_NEU = (3.0, -16.0, 36.0, -48.0, 25.0)          # nodes N-5..N-1 for i = N-1, eq. (15)


# ============================================================ FDM4-INS-TIP

def fdm4_rows(M, N):
    """List of (node i, {node j: coefficient}) for the unscaled FDM4 rows.

    Node 0 (the prescribed base value) is included so that the caller can
    move it to the right-hand side.
    """
    if N < 7:
        raise ValueError("FDM4-INS-TIP needs N >= 7")
    h = 1.0 / (N - 1)
    mu = 12.0 * M * M * h * h
    n = N - 1
    rows = [(1, {j: a - (mu if j == 1 else 0.0) for j, a in enumerate(C_BASE)})]
    for i in range(2, n - 1):
        rows.append((i, {i + k - 2: a - (mu if k == 2 else 0.0)
                         for k, a in enumerate(C_INT)}))
    rows.append((n - 1, {n - 5 + k: a - (mu if k == 4 else 0.0)
                         for k, a in enumerate(C_TIP)}))
    rows.append((n, {n - 4 + k: a for k, a in enumerate(C_NEU)}))
    return rows


def _put(ab, r, c0, coeffs):
    """Write coeffs into Python row r, columns c0, c0+1, ... (band storage)."""
    for k, a in enumerate(coeffs):
        c = c0 + k
        ab[KU + r - c, c] = a


def assemble_fdm4(M, N, S, theta0=1.0):
    """Return (ab, b) for scipy.linalg.solve_banded((4, 4), ab, b)."""
    if N < 7:
        raise ValueError("FDM4-INS-TIP needs N >= 7")
    h = 1.0 / (N - 1)
    mu = 12.0 * M * M * h * h
    m = N - 1                                   # number of unknowns
    X = np.linspace(0.0, 1.0, N)
    Sv = np.broadcast_to(np.asarray(S(X), dtype=float), (N,))
    ab = np.zeros((KL + KU + 1, m))
    # Interior rows r = 1..m-3 (nodes 2..N-3): fill the five central diagonals.
    # Row r = 1 (node 2) has no column for offset -2: that entry multiplies
    # the prescribed node 0 and is moved to b below.
    for k, a in enumerate(C_INT):
        d = k - 2                               # column offset c - r
        r0 = max(1, -d)
        ab[KU - d, r0 + d:m - 2 + d] = a - (mu if d == 0 else 0.0)
    # Row r = 0 (node 1): columns 0..4 (nodes 1..5); node 0 goes to b.
    _put(ab, 0, 0, (C_BASE[1] - mu,) + C_BASE[2:])
    # Row r = m-2 (node N-2): columns m-6..m-1 (nodes N-6..N-1).
    _put(ab, m - 2, m - 6, C_TIP[:4] + (C_TIP[4] - mu, C_TIP[5]))
    # Row r = m-1 (node N-1, Neumann): columns m-5..m-1 (nodes N-5..N-1).
    _put(ab, m - 1, m - 5, C_NEU)
    # Right-hand side.
    b = np.empty(m)
    b[:m - 1] = -12.0 * h * h * Sv[1:N - 1]     # second-derivative rows
    b[0] -= C_BASE[0] * theta0                  # -10*theta0 in row 1 (node 1)
    b[1] -= C_INT[0] * theta0                   # +1*theta0 in row 2 (node 2)
    b[m - 1] = 0.0                              # Neumann row
    return ab, b


def solve_fdm4(M, N, S, theta0=1.0):
    """Return (X, Theta) on all N nodes, with Theta[0] = theta0."""
    ab, b = assemble_fdm4(M, N, S, theta0)
    th = solve_banded((KL, KU), ab, b)
    return np.linspace(0.0, 1.0, N), np.concatenate(([theta0], th))


def dense_fdm4(M, N, scaled=True):
    """Dense (N-1)x(N-1) FDM4 matrix; scaled=True gives D_h^{-1} A_h (eq. (17))."""
    h = 1.0 / (N - 1)
    A = np.zeros((N - 1, N - 1))
    for i, coeffs in fdm4_rows(M, N):
        for j, a in coeffs.items():
            if j > 0:
                A[i - 1, j - 1] = a
        if scaled:
            A[i - 1] /= (12.0 * h) if i == N - 1 else (12.0 * h * h)
    return A


# ============================================================ FDM2 comparator

def assemble_fdm2(M, N, S, theta0=1.0):
    """Second-order baseline FDM2, band storage with bandwidths (1, 1).

    Interior i = 1..N-2:  Theta_{i-1} - (2 + M^2 h^2) Theta_i + Theta_{i+1}
                          = -h^2 S(X_i).
    Tip i = N-1 (ghost node Theta_N = Theta_{N-2}, central O(h^2) Neumann):
                          2 Theta_{N-2} - (2 + M^2 h^2) Theta_{N-1}
                          = -h^2 S(X_{N-1}).
    Theta_0 = theta0 is moved to the right-hand side of row i = 1.
    Returns (ab, b) for scipy.linalg.solve_banded((1, 1), ab, b).
    """
    if N < 3:
        raise ValueError("FDM2 needs N >= 3")
    h = 1.0 / (N - 1)
    m = N - 1
    X = np.linspace(0.0, 1.0, N)
    Sv = np.broadcast_to(np.asarray(S(X), dtype=float), (N,))
    ab = np.zeros((3, m))
    ab[0, 1:] = 1.0                       # super-diagonal A[r, r+1]
    ab[1, :] = -(2.0 + M * M * h * h)     # diagonal
    ab[2, :-1] = 1.0                      # sub-diagonal A[r+1, r]
    ab[2, m - 2] = 2.0                    # A[m-1, m-2] = 2 (ghost-node tip row)
    b = -h * h * Sv[1:].copy()
    b[0] -= theta0
    return ab, b


def solve_fdm2(M, N, S, theta0=1.0):
    """Return (X, Theta) of FDM2 on all N nodes, with Theta[0] = theta0."""
    ab, b = assemble_fdm2(M, N, S, theta0)
    th = solve_banded((1, 1), ab, b)
    return np.linspace(0.0, 1.0, N), np.concatenate(([theta0], th))


# ============================================================ benchmarks

Q_II = 0.5     # Case II: uniform source S = Q
Q0_III = 1.0   # Case III: linear source S = Q0 X
OMEGA = 3.0    # Case IV: manufactured solution (2 + cos 3X + 3X sin 3)/3


def case(name, M):
    """Return (S, Theta_exact) for benchmark Case 'I', 'II', 'III' or 'IV'."""
    cM = np.cosh(M)

    def base(X):
        return np.cosh(M * (1.0 - X)) / cM

    if name == "I":
        return (lambda X: np.zeros_like(X)), base
    if name == "II":
        Q = Q_II
        return ((lambda X: Q + np.zeros_like(X)),
                lambda X: (1.0 - Q / M**2) * base(X) + Q / M**2)
    if name == "III":
        Q0 = Q0_III
        return ((lambda X: Q0 * X),
                lambda X: base(X) + Q0 / M**2 * (X - np.sinh(M * X) / (M * cM)))
    if name == "IV":
        w = OMEGA

        def th(X):
            return (2.0 + np.cos(w * X) + w * np.sin(w) * X) / 3.0

        return (lambda X: w * w * np.cos(w * X) / 3.0 + M * M * th(X)), th
    raise ValueError(name)


def base_heat_rate(X, theta, M, S, method="balance"):
    """Dimensionless base heat-transfer rate Q_b = -Theta'(0) from nodal values.

    method="balance"  : Q_b = int_0^1 (M^2 Theta - S) dX (integrate eq. (3) and
                        use Theta'(1) = 0), composite Simpson rule; N must be odd.
                        Fourth order for the FDM4 solution.
    method="onesided" : Q_b = (25 T0 - 48 T1 + 36 T2 - 16 T3 + 3 T4) / (12 h).
    method="trapezoid": the balance form with the trapezoidal rule (used with
                        the second-order FDM2 solution).
    For a fin without internal source the efficiency is Q_b / M^2 (tanh M / M
    for Case I).
    """
    X = np.asarray(X, dtype=float)
    theta = np.asarray(theta, dtype=float)
    N = X.size
    h = 1.0 / (N - 1)
    if method == "onesided":
        return (25 * theta[0] - 48 * theta[1] + 36 * theta[2]
                - 16 * theta[3] + 3 * theta[4]) / (12.0 * h)
    g = M * M * theta - np.broadcast_to(np.asarray(S(X), dtype=float), (N,))
    if method == "trapezoid":
        return h * (g.sum() - 0.5 * (g[0] + g[-1]))
    if method == "balance":
        if N % 2 == 0:
            raise ValueError("Simpson rule needs an odd number of nodes")
        return h / 3.0 * (g[0] + g[-1] + 4.0 * g[1:-1:2].sum() + 2.0 * g[2:-1:2].sum())
    raise ValueError(method)


def errors(theta_num, theta_ex, h):
    """Max-norm error and discrete L2_h error (h * sum_{i=1}^{N-1} e_i^2)^(1/2)."""
    e = theta_num - theta_ex
    return np.max(np.abs(e)), np.sqrt(h * np.sum(e[1:] ** 2))


if __name__ == "__main__":
    # Self-check: Case I, M = 1.5 (compare with Table 3).
    S, ex = case("I", 1.5)
    print("   N    FDM4 max-norm   FDM2 max-norm")
    for N in (11, 21, 41, 81, 161, 321):
        X, t4 = solve_fdm4(1.5, N, S)
        _, t2 = solve_fdm2(1.5, N, S)
        h = 1.0 / (N - 1)
        print("%4d    %.2e        %.2e" % (N, errors(t4, ex(X), h)[0],
                                          errors(t2, ex(X), h)[0]))
