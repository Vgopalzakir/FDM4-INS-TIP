# FDM4-INS-TIP — supplementary code

Reference implementation for the article *A Fourth-Order Finite-Difference Method
for the Steady Straight Convective Fin with Insulated Tip and Arbitrary Axial Source*.

Problem solved:

    Theta''(X) - M^2 Theta(X) + S(X) = 0,  0 < X < 1,  Theta(0) = 1,  Theta'(1) = 0.

## Files and the functions the article refers to

| File | Contents |
|---|---|
| `fdm4_ins_tip.py` | **FDM4-INS-TIP**: `fdm4_rows`, `assemble_fdm4`, `solve_fdm4`, `dense_fdm4` (Algorithm 1, eqs. (9)–(18)).<br>**FDM2 comparator**: `assemble_fdm2`, `solve_fdm2` (section *Protocol, comparator and round-off diagnostics*).<br>**Benchmarks**: `case` (Cases I–IV, eqs. (27)–(30)) and `errors` (norms of eq. (7)).<br>**Derived quantities**: `base_heat_rate` (base heat-transfer rate and fin efficiency, Table 10). |
| `hp_check.py` | 40-significant-digit solves of the FDM4 system (`solve_hp`, Table 6, Figs. 2–8) and of the FDM2 system (`solve_fdm2_hp`), and the bisection for equal-accuracy grids (`equal_accuracy_N`, section *Accuracy and cost*). |
| `verify_identities.py` | Exact Bernstein certificates of the Peano-kernel signs (Lemmas 1–3, Appendix A, Table A1); checks of Lemmas 4–5 and the identities of Step (B); conditions (D1)–(D3) of Step (D) and the mesh bound h₁(M) of Theorem 1. |
| `run_benchmarks.py` | Regenerates the data of Tables 1–10, the equal-accuracy comparison and the sweeps of Figs. 7–8 into `results/*.json`. |
| `requirements.txt` | Package versions with which the reported results were produced. |
| `make_figures.py` | Draws Figures 1–8 and the graphical abstract from `results/*.json` into `figures/`. |

### FDM2 comparator (`assemble_fdm2`, `solve_fdm2` in `fdm4_ins_tip.py`)

Same grid as FDM4. Interior rows, i = 1, …, N−2:

    Theta_{i-1} - (2 + M^2 h^2) Theta_i + Theta_{i+1} = -h^2 S(X_i),

with Theta_0 = 1 moved to the right-hand side. Tip row (ghost node Theta_N = Theta_{N-2}):

    2 Theta_{N-2} - (2 + M^2 h^2) Theta_{N-1} = -h^2 S(X_{N-1}).

The tridiagonal system is solved with `scipy.linalg.solve_banded((1, 1), ab, b)`.

## Requirements

All reported results were produced with Python 3.13, NumPy 2.5.3, SciPy 1.18.1 and
Matplotlib 3.11.2 (figures only); `requirements.txt` pins these versions:

```bash
python -m pip install -r requirements.txt
```

No lower version limits are claimed, because older versions were not tested.
`hp_check.py` uses only the Python standard library (plus `fdm4_ins_tip.py`).

## Archive

Persistent archive of this code: https://doi.org/10.5281/zenodo.XXXXXXX (DOI to be inserted).

## Reproducing the article

| Output in the article | Command | Written to |
|---|---|---|
| Tables 1–6 | `python run_benchmarks.py` | `results/convergence.json` |
| Table 7 | `python run_benchmarks.py` | `results/conditioning.json` |
| Table 8 | `python run_benchmarks.py` | `results/ablation.json` |
| Table 9 and the equal-accuracy grids (*Accuracy and cost*) | `python run_benchmarks.py` | `results/timing.json`, `results/equal_accuracy.json` |
| Table 10 (*Derived quantities*) | `python run_benchmarks.py` | `results/heat_rate.json` |
| Figures 1–8 and the graphical abstract | `python make_figures.py` (after `run_benchmarks.py`) | `figures/*.png` |
| Table A1, Lemmas 4–5, Step (B) identities, h₁(M) of Theorem 1 | `python verify_identities.py` | printed |
| Self-checks (Table 3, Table 6) | `python fdm4_ins_tip.py`, `python hp_check.py` | printed |

`run_benchmarks.py` takes about a minute on a 2.3 GHz Xeon processor, most of it in the 40-digit solves.

## Usage

```bash
python fdm4_ins_tip.py          # self-check: FDM4 and FDM2, Case I, M = 1.5 (Table 3)
python hp_check.py              # 40-digit errors, Case I, M = 1.5 (Table 6)
python verify_identities.py     # identities of the convergence proof
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python run_benchmarks.py
python make_figures.py
```

Minimal use of both solvers:

```python
from fdm4_ins_tip import solve_fdm4, solve_fdm2

S = lambda X: 0.5 + 0.0 * X                 # Case II source
X, theta4 = solve_fdm4(M=1.5, N=41, S=S)    # fourth order
X, theta2 = solve_fdm2(M=1.5, N=41, S=S)    # second-order comparator
```

`S` must accept a NumPy array of nodes and return an array (or a scalar) of
source values. Node `i` (1 <= i <= N-1) is stored in Python row and column `i - 1`;
the FDM4 band array has shape `(9, N - 1)` with `A[r, c] = ab[4 + r - c, c]`, as
required by `scipy.linalg.solve_banded((4, 4), ab, b)`.

Wall times (Table 9, `results/timing.json` and `results/equal_accuracy.json`) depend
on the machine and vary from run to run; all error values are machine independent up
to round-off.
