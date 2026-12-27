"""
verify_identities.py -- checks of the algebraic facts used in the convergence
proof: exact Bernstein certificates for the Peano-kernel signs of Lemmas 1-3
(Appendix A, Table A1), Lemmas 4-5, the identities of Step (B), and the
conditions (D1)-(D3) of Step (D) with the mesh bound h_1(M) of Theorem 1.

    python verify_identities.py
"""
from fractions import Fraction as Fr
from math import comb, factorial

import numpy as np

import fdm4_ins_tip as f

rng = np.random.default_rng(1)


def peano(nodes, w, scale, deriv, p, t):
    """Peano kernel of E(u) = sum w_k u(k)/scale - u^(deriv)(0), exact for deg < p."""
    K = sum(wk * np.maximum(k - t, 0.0) ** (p - 1) for k, wk in zip(nodes, w))
    K = K / factorial(p - 1) / scale
    d = p - 1 - deriv
    return K - np.maximum(-t, 0.0) ** d / factorial(d)


def kernel_power_form(nodes, w, scale, deriv, p, a):
    """Exact power-form coefficients c_k of K(a + s), 0 <= s <= 1 (Fractions)."""
    d = p - 1
    c = [Fr(0)] * (d + 1)
    for k, wk in zip(nodes, w):
        u = k - a                     # (k - a - s)_+ = (u - s) on [0, 1] if u >= 1
        if u >= 1:
            for j in range(d + 1):
                c[j] += Fr(int(wk), scale) * comb(d, j) * Fr(u) ** (d - j) * (-1) ** j / factorial(d)
    e = d - deriv                     # (-a - s)_+^e / e!
    if -a >= 1:
        for j in range(e + 1):
            c[j] -= comb(e, j) * Fr(-a) ** (e - j) * (-1) ** j / Fr(factorial(e))
    return c


def bernstein(c):
    """Bernstein coefficients b_j = sum_{k<=j} C(j,k)/C(d,k) c_k."""
    d = len(c) - 1
    return [sum(Fr(comb(j, k), comb(d, k)) * c[k] for k in range(j + 1)) for j in range(d + 1)]


def step_d_quantities(M, n):
    """Explicit coefficient bounds of Step (D) for mesh h = 1/n."""
    h = 1.0 / n
    nu = M * M * h * h
    rs = 6.0 - np.sqrt(36.0 - 12.0 * nu)
    rb = 6.0 + np.sqrt(36.0 - 12.0 * nu)
    sg = np.arccosh(1.0 + rs / 2.0)                       # 2 cosh(sigma) = 2 + r_s
    rho = ((2.0 + rb) - np.sqrt((2.0 + rb) ** 2 - 4.0)) / 2.0
    lam = (1.0 - rho) ** 6 / rho
    eps = rho ** (n - 5) * (1.0 - rho) ** 6
    chi = (25 - 48 * rho + 36 * rho**2 - 16 * rho**3 + 3 * rho**4) / 12.0
    etaL = sg**6 * max(np.sinh(5 * sg) / np.sinh(n * sg), np.cosh((n + 1) * sg) / np.cosh(n * sg))
    etaR = sg**6 * max(np.sinh((n + 1) * sg) / np.sinh(n * sg), np.cosh(5 * sg) / np.cosh(n * sg))
    pA = n * sg / np.tanh(n * sg) * (1.0 - sg**4 / 5.0)
    qB = sg**5 * np.sinh(4 * sg) / (5.0 * h)
    qC = 32.0 * rho ** (n - 4) / (3.0 * h)
    wd = (2 * etaR + eps) / (lam * h)
    wc = (2 * etaL + h * eps) / lam
    wb = wc + h * rho**n
    wa = (qB + qC + chi * wd) / pA
    return dict(nu=nu, lam=lam, chi=chi, pA=pA, omega=max(wa, wb, wc, wd))


def step_d_ok(M, n):
    """Conditions of Theorem 1: n >= 8, nu <= 3, (D1) omega <= 1/2, (D2) p_A >= 1/2, (D3) lam >= 2 chi + 1."""
    if n < 8 or M * M / n**2 > 3.0:
        return False
    q = step_d_quantities(M, n)
    return q["omega"] <= 0.5 and q["pA"] >= 0.5 and q["lam"] >= 2 * q["chi"] + 1


def h1(M, n_max=20000):
    """h_1(M) = 1/n_0(M), n_0 the smallest n >= 8 with (D1)-(D3) for all n0 <= n <= n_max."""
    n0 = n_max
    while n0 > 8 and step_d_ok(M, n0 - 1):
        n0 -= 1
    if not all(step_d_ok(M, n) for n in range(n0, n_max + 1)):
        raise RuntimeError("conditions fail for some n <= n_max")
    return n0


def main():
    # Lemmas 1-3: exact Bernstein certificates of the Peano-kernel signs (Table A1).
    for name, nodes, w, deriv, p, lo, hi, sign in [
        ("Lemma 1 (interior)", [-2, -1, 0, 1, 2], f.C_INT, 2, 6, -2, 2, -1),
        ("Lemma 2 (closure) ", [-1, 0, 1, 2, 3, 4], f.C_BASE, 2, 6, -1, 4, +1),
        ("Lemma 3 (Neumann) ", [-4, -3, -2, -1, 0], f.C_NEU, 1, 5, -4, 0, -1)]:
        total, ok = Fr(0), True
        for a in range(lo, hi):
            b = bernstein(kernel_power_form(nodes, w, 12, deriv, p, a))
            ok &= all(sign * bj >= 0 for bj in b)
            total += sum(b) / len(b)          # integral of a Bernstein polynomial on [0,1]
            print("  %s [%2d,%2d]: %s" % (name, a, a + 1, ", ".join(str(bj) for bj in b)))
        print("%s: all Bernstein coefficients %s 0: %s; integral = %s"
              % (name, ">=" if sign > 0 else "<=", ok, total))

    # Floating-point cross-check of the integrals (trapezoidal sum; any NumPy version).
    for name, nodes, w, scale, deriv, p, lo, hi, exact in [
        ("interior (Lemma 1)", [-2, -1, 0, 1, 2], f.C_INT, 12, 2, 6, -2, 2, -1 / 90),
        ("closure  (Lemma 2)", [-1, 0, 1, 2, 3, 4], f.C_BASE, 12, 2, 6, -1, 4, 13 / 180),
        ("Neumann  (Lemma 3)", [-4, -3, -2, -1, 0], f.C_NEU, 12, 1, 5, -4, 0, -1 / 5)]:
        t = np.linspace(lo, hi, 400001)
        K = peano(nodes, w, scale, deriv, p, t)
        dt = t[1] - t[0]
        integral = dt * (K.sum() - 0.5 * (K[0] + K[-1]))
        print("%s: integral %.10f (exact %.10f), min %.2e, max %.2e"
              % (name, integral, exact, K.min(), K.max()))

    # Lemma 4: closure rows = central stencil with quintic ghost values.
    for M, N in ((0.7, 9), (2.3, 17)):
        n = N - 1
        V = rng.standard_normal(N)
        rows = dict(f.fdm4_rows(M, N))
        a = (6, -15, 20, -15, 6, -1)
        gL = sum(ak * V[k] for k, ak in enumerate(a))
        gR = sum(ak * V[n - k] for k, ak in enumerate(a))
        Ve = np.concatenate(([gL], V, [gR]))         # index shift +1
        mu = 12 * M * M / n**2
        L = lambda i: (-Ve[i - 1] + 16 * Ve[i] - (30 + mu) * Ve[i + 1]
                       + 16 * Ve[i + 2] - Ve[i + 3])
        r1 = sum(c * V[j] for j, c in rows[1].items())
        rn = sum(c * V[j] for j, c in rows[n - 1].items())
        print("Lemma 4 (M=%g, N=%d): |row1 - L(1)| = %.1e, |row(N-2) - L(N-2)| = %.1e"
              % (M, N, abs(r1 - L(1)), abs(rn - L(n - 1))))

    # Lemma 5: 12 h^2 (L_h V)_i = -(Q P V)_i.
    mu1 = 0.17
    rs, rb = 6 - np.sqrt(36 - 12 * mu1), 6 + np.sqrt(36 - 12 * mu1)
    V = rng.standard_normal(9)
    P = lambda i: -V[i - 1] + (2 + rb) * V[i] - V[i + 1]
    QP = -P(3) + (2 + rs) * P(4) - P(5)
    lhs = -V[2] + 16 * V[3] - (30 + 12 * mu1) * V[4] + 16 * V[5] - V[6]
    print("Lemma 5: |12h^2 L V + QPV| = %.1e; r_s + r_b = %.12f, r_s r_b / (12 nu) = %.12f"
          % (abs(lhs + QP), rs + rb, rs * rb / (12 * mu1)))

    # Step (B): l_L(W) = -4 D2W_1 + 6 D2W_2 - 4 D2W_3 + D2W_4 when W_0 = 0.
    W = np.concatenate(([0.0], rng.standard_normal(6)))
    lL = 14 * W[1] - 20 * W[2] + 15 * W[3] - 6 * W[4] + W[5]
    d2 = lambda i: W[i + 1] - 2 * W[i] + W[i - 1]
    print("Step (B1) identity: %.1e" % abs(lL - (-4 * d2(1) + 6 * d2(2) - 4 * d2(3) + d2(4))))

    # Step (B): 12 h (dh W) = 25 v_{n-1} - 23 v_{n-2} + 13 v_{n-3} - 3 v_{n-4}, v_i = W_{i+1} - W_i.
    W = rng.standard_normal(8)
    n = 7
    v = np.diff(W)
    lhs = 25 * W[n] - 48 * W[n - 1] + 36 * W[n - 2] - 16 * W[n - 3] + 3 * W[n - 4]
    print("Step (B2) identity: %.1e"
          % abs(lhs - (25 * v[n - 1] - 23 * v[n - 2] + 13 * v[n - 3] - 3 * v[n - 4])))

    # Limiting constants lambda, chi of step (C) as h -> 0 (r_b -> 12).
    rho = 7 - 4 * np.sqrt(3)
    lam = (1 - rho) ** 6 / rho
    chi0 = (25 - 48 * rho + 36 * rho**2 - 16 * rho**3 + 3 * rho**4) / 12
    print("rho_0 = %.6f, lambda_0 = %.4f, chi_0 = %.4f" % (rho, lam, chi0))

    # Step (D): conditions (D1)-(D3) and the mesh bound h_1(M) of Theorem 1.
    for M in (0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0):
        n0 = h1(M)
        print("M = %4.1f: h_1(M) = 1/%d" % (M, n0))
    bad = [M for M in np.round(np.arange(0.05, 5.0 + 1e-9, 0.05), 2) if h1(M) != 8]
    print("M = 0.05, 0.10, ..., 5 (n = 8..20000): h_1(M) = 1/8 for every M: %s" % (not bad))
    worst = max(step_d_quantities(M, N - 1)["omega"]
                for M in (0.5, 1.0, 1.5, 2.0, 3.0) for N in (11, 21, 41, 81, 161, 321))
    lmin = min(step_d_quantities(M, N - 1)["lam"]
               for M in (0.5, 1.0, 1.5, 2.0, 3.0) for N in (11, 21, 41, 81, 161, 321))
    pmin = min(step_d_quantities(M, N - 1)["pA"]
               for M in (0.5, 1.0, 1.5, 2.0, 3.0) for N in (11, 21, 41, 81, 161, 321))
    print("grids of the article: max omega = %.2e, min lambda = %.4f, min p_A = %.3f"
          % (worst, lmin, pmin))


if __name__ == "__main__":
    main()
