"""
run_benchmarks.py -- regenerates the data of every table and figure of the article.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python run_benchmarks.py

Writes results/*.json (read by make_figures.py):
    convergence.json     Tables 1-6 (FDM4 and FDM2 errors, orders, round-off)
    conditioning.json    Table 7    (stability constant, condition number)
    ablation.json        Table 8    (boundary-closure ablation)
    timing.json          Table 9    (wall times on identical grids)
    equal_accuracy.json  text of "Accuracy and cost" (FDM2 grid at equal accuracy)
    heat_rate.json       Table 10 and text of "Derived quantities" (base heat rate, efficiency)
    sweep.json           Figures 7 and 8 (error versus M)

Uses fdm4_ins_tip.py (double precision, FDM4 and FDM2) and hp_check.py
(40-digit reference).
"""
import json
import os
import platform
import time

import numpy as np
import scipy
from scipy.linalg import solve_banded

import fdm4_ins_tip as f
import hp_check as hp

MS = (0.5, 1.0, 1.5, 2.0, 3.0)
CASES = ("I", "II", "III", "IV")
NS = (11, 21, 41, 81, 161, 321)
SAT = 0.10   # flag a row when round-off exceeds 10 % of the FDM4 max-norm error

os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)


def order(e):
    return [None] + [float(np.log(e[k - 1] / e[k]) / np.log(2.0)) for k in range(1, len(e))]


def convergence_tables():
    """Tables 1-6: FDM4 and FDM2 errors, observed orders and round-off diagnostics."""
    out = {}
    for M in MS:
        for c in CASES:
            S, ex = f.case(c, M)
            rec = {k: [] for k in ("e4inf", "e4l2", "e2inf", "e2l2", "trunc",
                                   "roundoff", "backward")}
            for N in NS:
                h = 1.0 / (N - 1)
                X, t4 = f.solve_fdm4(M, N, S)
                _, t2 = f.solve_fdm2(M, N, S)
                a, b = f.errors(t4, ex(X), h)
                rec["e4inf"].append(float(a))
                rec["e4l2"].append(float(b))
                a, b = f.errors(t2, ex(X), h)
                rec["e2inf"].append(float(a))
                rec["e2l2"].append(float(b))
                thp, exhp = hp.solve_hp(M, N, c)
                rec["trunc"].append(max(abs(float(p - q)) for p, q in zip(thp, exhp)))
                rec["roundoff"].append(float(max(abs(t4[i] - float(thp[i])) for i in range(N))))
                # normwise backward error of the computed double solution
                A = f.dense_fdm4(M, N, scaled=False)
                ab, bb = f.assemble_fdm4(M, N, S)
                x = t4[1:]
                r = bb - A @ x
                rec["backward"].append(float(np.max(np.abs(r)) /
                                             (np.linalg.norm(A, np.inf) * np.max(np.abs(x))
                                              + np.max(np.abs(bb)))))
            for k in ("e4inf", "e4l2", "e2inf", "e2l2"):
                rec["p_" + k] = order(rec[k])
            rec["saturated"] = [bool(ro > SAT * e) for ro, e in zip(rec["roundoff"], rec["e4inf"])]
            rec["p_trunc"] = order(rec["trunc"])
            out["%g|%s" % (M, c)] = rec
    json.dump(out, open("results/convergence.json", "w"), indent=1)
    return out


def conditioning_table():
    """Table 7: ||inv(scaled A)||_inf, kappa_inf(A) and column weights of the inverse."""
    out = []
    for N in (11, 21, 41, 81, 161, 321, 641, 1281, 2561):
        row = {"N": N}
        for M in MS:
            A = f.dense_fdm4(M, N, scaled=False)
            At = f.dense_fdm4(M, N, scaled=True)
            Ai = np.linalg.inv(At)
            row["CS_%g" % M] = float(np.max(np.sum(np.abs(Ai), axis=1)))
            row["kappa_%g" % M] = float(np.linalg.norm(A, np.inf) *
                                        np.max(np.sum(np.abs(np.linalg.inv(A)), axis=1)))
            h = 1.0 / (N - 1)
            row["col1_%g" % M] = float(np.max(np.abs(Ai[:, 0])) / h**2)
            row["coltip_%g" % M] = float(np.max(np.abs(Ai[:, -2])) / h)
            row["colneu_%g" % M] = float(np.max(np.abs(Ai[:, -1])))
        out.append(row)
    json.dump(out, open("results/conditioning.json", "w"), indent=1)
    return out


def variant_matrix(M, N, S, left="6pt", right="6pt", neu="5pt"):
    """Dense FDM4 system with alternative boundary rows (ablation study, Table 8)."""
    h = 1.0 / (N - 1)
    n = N - 1
    mu = 12.0 * M * M * h * h
    X = np.linspace(0.0, 1.0, N)
    Sv = np.broadcast_to(np.asarray(S(X), dtype=float), (N,))
    A = np.zeros((n, n))
    b = np.zeros(n)
    for node, co in f.fdm4_rows(M, N):
        rhs = -12.0 * h * h * Sv[node] if node < n else 0.0
        if node == 1 and left == "3pt":
            co = {0: 12.0, 1: -24.0 - mu, 2: 12.0}
        if node == 1 and left == "5pt":
            co = {0: 11.0, 1: -20.0 - mu, 2: 6.0, 3: 4.0, 4: -1.0}
        if node == n - 1 and right == "3pt":
            co = {n: 12.0, n - 1: -24.0 - mu, n - 2: 12.0}
        if node == n - 1 and right == "5pt":
            co = {n: 11.0, n - 1: -20.0 - mu, n - 2: 6.0, n - 3: 4.0, n - 4: -1.0}
        if node == n and neu == "ghost":     # FDM2 tip row, multiplied by 12
            co = {n - 1: 24.0, n: -24.0 - mu}
            rhs = -12.0 * h * h * Sv[n]
        if node == n and neu == "4pt":       # third-order (11,-18,9,-2)/(6h)
            co = {n: 22.0, n - 1: -36.0, n - 2: 18.0, n - 3: -4.0}
        for j, a in co.items():
            if j == 0:
                b[node - 1] -= a
            else:
                A[node - 1, j - 1] += a
        b[node - 1] += rhs
    return X, np.concatenate(([1.0], np.linalg.solve(A, b)))


VARIANTS = [
    ("FDM4-INS-TIP (reference)", {}),
    ("Neumann row: ghost node, O(h^2)", {"neu": "ghost"}),
    ("Neumann row: 4-point, O(h^3)", {"neu": "4pt"}),
    ("Both closure rows: 5-point, O(h^3)", {"left": "5pt", "right": "5pt"}),
    ("Near-base row: 3-point, O(h^2)", {"left": "3pt"}),
    ("Near-tip row: 3-point, O(h^2)", {"right": "3pt"}),
]


def ablation_table(M=1.5, c="IV"):
    """Table 8: maximum-norm error with individual boundary rows replaced."""
    S, ex = f.case(c, M)
    out = []
    for name, kw in VARIANTS:
        e = []
        for N in NS:
            X, t = variant_matrix(M, N, S, **kw)
            e.append(float(np.max(np.abs(t - ex(X)))))
        out.append({"variant": name, "e": e, "p": order(e)})
    json.dump(out, open("results/ablation.json", "w"), indent=1)
    return out


def timing(reps=1000):
    """Table 9: median wall time of FDM4 and FDM2 on identical grids."""
    S, _ = f.case("III", 1.5)
    out = {"python": platform.python_version(), "numpy": np.__version__,
           "scipy": scipy.__version__, "cpu": platform.processor() or platform.machine(),
           "reps": reps, "rows": []}
    for N in (321, 2561, 20481):
        row = {"N": N}
        for name, asm, bw in (("fdm4", f.assemble_fdm4, (4, 4)),
                              ("fdm2", f.assemble_fdm2, (1, 1))):
            tot, sol = [], []
            for _ in range(reps):
                t0 = time.perf_counter()
                ab, b = asm(1.5, N, S)
                t1 = time.perf_counter()
                solve_banded(bw, ab, b)
                t2 = time.perf_counter()
                tot.append(t2 - t0)
                sol.append(t2 - t1)
            row[name + "_total"] = float(np.median(tot))
            row[name + "_solve"] = float(np.median(sol))
        out["rows"].append(row)
    json.dump(out, open("results/timing.json", "w"), indent=1)
    return out


def equal_accuracy(M=1.5, c="I", N4s=(21, 81), reps=1000):
    """FDM2 grid needed to match FDM4 accuracy, and the wall time of both.

    The target is the 40-digit FDM4 error; the FDM2 grid is found by bisection
    on the 40-digit FDM2 error (hp_check.equal_accuracy_N), because near
    N = 10^4 the double-precision FDM2 error is dominated by round-off and is
    not monotone in N.  The double-precision errors are recorded as well.
    """
    S, ex = f.case(c, M)
    out = []
    for N4 in N4s:
        th, exh = hp.solve_hp(M, N4, c)
        target = max(abs(float(p - q)) for p, q in zip(th, exh))
        N2 = hp.equal_accuracy_N(M, c, target)
        rec = {"N_fdm4": N4, "target": target, "N_fdm2": N2,
               "fdm2_err_hp": hp.fdm2_error_hp(M, N2, c),
               "fdm2_err_hp_Nminus1": hp.fdm2_error_hp(M, N2 - 1, c)}
        X, t = f.solve_fdm2(M, N2, S)
        rec["fdm2_err_double"] = float(np.max(np.abs(t - ex(X))))
        X, t = f.solve_fdm4(M, N4, S)
        rec["fdm4_err_double"] = float(np.max(np.abs(t - ex(X))))
        for name, asm, bw, N in (("fdm4", f.assemble_fdm4, (4, 4), N4),
                                 ("fdm2", f.assemble_fdm2, (1, 1), N2)):
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter()
                solve_banded(bw, *asm(M, N, S))
                ts.append(time.perf_counter() - t0)
            rec[name] = float(np.median(ts))
        out.append(rec)
    json.dump(out, open("results/equal_accuracy.json", "w"), indent=1)
    return out


def heat_rate(Ms=MS, Ns4=(11, 21, 41), Ns2=(41, 321), N_order=(81, 161, 321)):
    """Table 10: efficiency error for Case I; base-rate orders for Cases III, IV."""
    out = {"efficiency": [], "orders": {}}
    for M in Ms:
        S, ex = f.case("I", M)
        row = {"M": M, "eta": float(np.tanh(M) / M)}
        for N in Ns4:
            X, t = f.solve_fdm4(M, N, S)
            row["fdm4_%d" % N] = float(abs(f.base_heat_rate(X, t, M, S) / M**2 - row["eta"]))
        for N in Ns2:
            X, t = f.solve_fdm2(M, N, S)
            row["fdm2_%d" % N] = float(abs(f.base_heat_rate(X, t, M, S, "trapezoid") / M**2
                                           - row["eta"]))
        out["efficiency"].append(row)
    exact_qb = {"III": lambda M: M * np.tanh(M) - (1.0 - 1.0 / np.cosh(M)) / M**2,
                "IV": lambda M: -np.sin(3.0)}
    for c in ("III", "IV"):
        for M in Ms:
            S, _ = f.case(c, M)
            rec = {}
            for meth in ("balance", "onesided"):
                e = []
                for N in (11,) + tuple(N_order):
                    X, t = f.solve_fdm4(M, N, S)
                    e.append(float(abs(f.base_heat_rate(X, t, M, S, meth) - exact_qb[c](M))))
                rec[meth] = e
            out["orders"]["%s|%g" % (c, M)] = rec
    json.dump(out, open("results/heat_rate.json", "w"), indent=1)
    return out


def sweep(Ns=(41,), Ms=None, with_hp=True):
    """Figures 7 and 8: FDM4 error versus M (double precision and 40-digit)."""
    Ms = np.round(np.arange(0.25, 5.0 + 1e-9, 0.05), 2) if Ms is None else Ms
    out = {}
    for N in Ns:
        for c in CASES:
            dbl, tr = [], []
            for M in Ms:
                S, ex = f.case(c, M)
                X, t = f.solve_fdm4(M, N, S)
                dbl.append(float(np.max(np.abs(t - ex(X)))))
                if with_hp:
                    th, exh = hp.solve_hp(M, N, c)
                    tr.append(max(abs(float(p - q)) for p, q in zip(th, exh)))
            out["%d|%s" % (N, c)] = {"M": [float(m) for m in Ms], "dbl": dbl, "trunc": tr}
    return out


if __name__ == "__main__":
    t = time.time()
    convergence_tables()
    print("convergence", time.time() - t)
    conditioning_table()
    print("conditioning", time.time() - t)
    ablation_table()
    timing()
    equal_accuracy()
    print("timing", time.time() - t)
    heat_rate()
    s1 = sweep((41,), with_hp=True)
    s2 = sweep((81, 161, 321, 641), Ms=np.round(np.arange(0.25, 5.0 + 1e-9, 0.125), 3))
    json.dump({**s1, **s2}, open("results/sweep.json", "w"), indent=1)
    print("done", time.time() - t)
