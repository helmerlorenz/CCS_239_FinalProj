"""
Newton-Raphson vs Fixed-Point Iteration: Optimum Finder
Run with:  streamlit run optimizer_app.py

Both methods solve f'(x) = 0 to locate a minimizer/maximizer of f(x):
  Newton-Raphson :  x_{n+1} = x_n - f'(x_n) / f''(x_n)
  Fixed-point    :  x_{n+1} = g(x_n),  g(x) = x -/+ alpha * f'(x)
Newton is itself a fixed-point iteration with g(x) = x - f'(x)/f''(x).
"""
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor, implicit_multiplication_application, parse_expr,
    standard_transformations,
)

X = sp.Symbol("x")
TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)
LOCALS = {"x": X, "e": sp.E, "pi": sp.pi, "ln": sp.log}


# ----------------------------------------------------------------- parsing
def poly_from_coeffs(text: str) -> sp.Expr:
    """'1, -3, 0, 2' -> x**3 - 3*x**2 + 2  (highest degree first)."""
    coeffs = [sp.nsimplify(c.strip()) for c in text.replace(";", ",").split(",") if c.strip()]
    if not coeffs:
        raise ValueError("Enter at least one coefficient.")
    n = len(coeffs) - 1
    return sum(c * X ** (n - i) for i, c in enumerate(coeffs))


def expr_from_text(text: str) -> sp.Expr:
    expr = parse_expr(text, local_dict=LOCALS, transformations=TRANSFORMS)
    extra = expr.free_symbols - {X}
    if extra:
        raise ValueError(f"Only the variable x is allowed (found {extra}).")
    return expr


# ---------------------------------------------------------------- methods
def newton(f1, f2, x0, tol, max_iter):
    rows, x, status = [], x0, "Max iterations reached"
    for n in range(max_iter):
        d1, d2 = f1(x), f2(x)
        if not (math.isfinite(d1) and math.isfinite(d2)):
            status = "Stopped: non-finite value"
            break
        if abs(d2) < 1e-14:
            rows.append((n, x, d1, d2, float("nan"), float("nan")))
            status = "Stopped: f''(x) is ~0 (Newton step undefined)"
            break
        x_new = x - d1 / d2
        err = abs(x_new - x)
        rows.append((n, x, d1, d2, x_new, err))
        x = x_new
        if err < tol:
            status = "Converged"
            break
        if abs(x) > 1e12:
            status = "Stopped: diverged"
            break
    return rows, x, status


def fixed_point(f1, f2, x0, tol, max_iter, alpha, maximize):
    sign = 1.0 if maximize else -1.0
    rows, x, status = [], x0, "Max iterations reached"
    for n in range(max_iter):
        d1 = f1(x)
        if not math.isfinite(d1):
            status = "Stopped: non-finite value"
            break
        x_new = x + sign * alpha * d1
        err = abs(x_new - x)
        rows.append((n, x, d1, f2(x), x_new, err))
        x = x_new
        if err < tol:
            status = "Converged"
            break
        if abs(x) > 1e12 or not math.isfinite(x):
            status = "Stopped: diverged"
            break
    return rows, x, status


def to_df(rows):
    return pd.DataFrame(rows, columns=["n", "x_n", "f'(x_n)", "f''(x_n)", "x_(n+1)", "|x_(n+1) - x_n|"])


def classify(f2, x):
    d2 = f2(x)
    if not math.isfinite(d2):
        return "undetermined"
    if d2 > 1e-9:
        return "local minimum (f'' > 0)"
    if d2 < -1e-9:
        return "local maximum (f'' < 0)"
    return "inconclusive (f'' ≈ 0: possible saddle/inflection)"


# ------------------------------------------------------------------ plots
def plot_function(f, a, b, runs):
    xs = np.linspace(a, b, 600)
    with np.errstate(all="ignore"):
        ys = f(xs)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(xs, ys, color="#1f3a5f", lw=2, label="f(x)")
    styles = {"Newton-Raphson": ("#d1495b", "o"), "Fixed-point": ("#2a9d8f", "s")}
    for name, rows, xstar in runs:
        col, mk = styles[name]
        pts = [r[1] for r in rows] + [xstar]
        pts = [p for p in pts if a <= p <= b]
        if pts:
            ax.plot(pts, f(np.array(pts)), mk + "-", color=col, ms=4, lw=0.8, alpha=0.8, label=f"{name} iterates")
        if a <= xstar <= b:
            ax.plot([xstar], [f(np.array([xstar]))[0]], "*", color=col, ms=16, mec="k")
    ax.axhline(0, color="grey", lw=0.5)
    ax.set_xlabel("x"); ax.set_ylabel("f(x)"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax.set_title("Function and iterates (stars = final approximation)")
    return fig


def plot_errors(runs):
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = {"Newton-Raphson": "#d1495b", "Fixed-point": "#2a9d8f"}
    for name, rows, _ in runs:
        errs = [r[5] for r in rows if r[5] == r[5] and r[5] > 0]
        if errs:
            ax.semilogy(range(1, len(errs) + 1), errs, "o-", ms=3, color=colors[name], label=name)
    ax.set_xlabel("iteration"); ax.set_ylabel("|x_(n+1) - x_n|  (log scale)")
    ax.grid(alpha=0.3, which="both"); ax.legend(); ax.set_title("Convergence speed")
    return fig


def plot_cobweb(g, rows, xstar, a, b):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    xs = np.linspace(a, b, 400)
    with np.errstate(all="ignore"):
        ax.plot(xs, g(xs), color="#2a9d8f", lw=2, label="y = g(x)")
    ax.plot(xs, xs, "k--", lw=1, label="y = x")
    px, py = [], []
    for r in rows[:40]:
        px += [r[1], r[1], r[4]]
        py += [r[1], r[4], r[4]]
    ax.plot(px, py, color="#d1495b", lw=0.8, label="cobweb")
    lo, hi = min(a, b), max(a, b)
    pad = (hi - lo) * 0.2
    ax.set_xlim(lo - pad, hi + pad)
    with np.errstate(all="ignore"):
        gy = g(np.linspace(lo - pad, hi + pad, 200))
    gy = gy[np.isfinite(gy)]
    if gy.size:
        ax.set_ylim(max(gy.min(), lo - 3 * (hi - lo)), min(gy.max(), hi + 3 * (hi - lo)))
    ax.set_title("Cobweb diagram (fixed-point)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    return fig


# --------------------------------------------------------------------- UI
st.set_page_config(page_title="Newton vs Fixed-Point Optimizer", layout="wide")
st.title("Optimum Finder: Newton-Raphson vs Fixed-Point Iteration")
st.caption("Both methods solve f′(x) = 0. Newton uses an adaptive step 1/f″(x); fixed-point uses a constant step α.")

EXAMPLES = {
    "Custom": ("x^4 - 3*x^3 + 2", "1, -3, 0, 0, 2"),
    "Minimum-cost can (V = 1000): 2πr² + 2000/r": ("2*pi*x^2 + 2000/x", ""),
    "Profit: -0.02x³ + 3x² - 50x - 200": ("-0.02*x^3 + 3*x^2 - 50*x - 200", "-0.02, 3, -50, -200"),
    "Trig mix: cos(x) + x²/10": ("cos(x) + x^2/10", ""),
    "Exponential: e^x - 3x": ("exp(x) - 3*x", ""),
}

with st.sidebar:
    st.header("1. Function")
    ex = st.selectbox("Example", list(EXAMPLES))
    mode = st.radio("Input mode", ["Expression", "Polynomial coefficients"], horizontal=True)
    if mode == "Expression":
        text = st.text_input("f(x) =", EXAMPLES[ex][0], help="Use x, ^ or **, sin, cos, tan, exp, log, sqrt, pi, e")
    else:
        default = EXAMPLES[ex][1] or "1, -3, 0, 0, 2"
        text = st.text_input("Coefficients, highest degree first", default,
                             help="aₙ, aₙ₋₁, …, a₁, a₀  e.g. '1, -3, 0, 0, 2' = x⁴ − 3x³ + 2")

    st.header("2. Interval (for plots)")
    a = st.number_input("Left endpoint a", value=-2.0)
    b = st.number_input("Right endpoint b", value=4.0)

    st.header("3. Method settings")
    goal = st.radio("Goal", ["Minimum", "Maximum"], horizontal=True)
    which = st.multiselect("Methods", ["Newton-Raphson", "Fixed-point"], default=["Newton-Raphson", "Fixed-point"])
    x0 = st.number_input("Initial guess x₀", value=3.0)
    alpha = st.number_input("Fixed-point step α", value=0.05, format="%.5f", step=0.01,
                            help="g(x) = x ∓ α·f′(x). Converges if |1 ∓ α·f″(x*)| < 1")
    tol = st.number_input("Tolerance", value=1e-8, format="%.1e")
    max_iter = int(st.number_input("Max iterations", value=100, min_value=1, max_value=5000))

try:
    f_expr = poly_from_coeffs(text) if mode == "Polynomial coefficients" else expr_from_text(text)
    f1_expr, f2_expr = sp.diff(f_expr, X), sp.diff(f_expr, X, 2)
    f = sp.lambdify(X, f_expr, "numpy")
    f1 = sp.lambdify(X, f1_expr, "math")
    f2 = sp.lambdify(X, f2_expr, "math")
    fnp = lambda v: np.asarray(f(v), dtype=float) * np.ones_like(v, dtype=float)
    f1m = lambda v: float(f1(v))
    f2m = lambda v: float(f2(v))
except Exception as e:  # noqa: BLE001
    st.error(f"Could not read the function: {e}")
    st.stop()

if a >= b:
    st.error("Left endpoint must be smaller than the right endpoint.")
    st.stop()
if not which:
    st.warning("Pick at least one method.")
    st.stop()

c1, c2, c3 = st.columns(3)
c1.latex("f(x) = " + sp.latex(f_expr))
c2.latex("f'(x) = " + sp.latex(f1_expr))
c3.latex("f''(x) = " + sp.latex(f2_expr))

runs = []
try:
    if "Newton-Raphson" in which:
        r, xs_, s = newton(f1m, f2m, x0, tol, max_iter)
        runs.append(("Newton-Raphson", r, xs_, s))
    if "Fixed-point" in which:
        r, xs_, s = fixed_point(f1m, f2m, x0, tol, max_iter, alpha, goal == "Maximum")
        runs.append(("Fixed-point", r, xs_, s))
except Exception as e:  # noqa: BLE001
    st.error(f"Evaluation failed (check that x₀ is inside the function's domain): {e}")
    st.stop()

st.subheader("Results")
cols = st.columns(len(runs))
for col, (name, rows, xstar, status) in zip(cols, runs):
    with col:
        st.markdown(f"**{name}**")
        st.metric("Iterations", len(rows))
        st.metric("Approximate stationary point x*", f"{xstar:.10g}")
        try:
            st.metric("f(x*)", f"{float(f(xstar)):.10g}")
            st.write("Type:", classify(f2m, xstar))
        except Exception:  # noqa: BLE001
            st.write("f(x*) undefined at this point.")
        (st.success if status == "Converged" else st.warning)(status)
        if not (a <= xstar <= b):
            st.info("x* lies outside [a, b]; plots are clipped to the interval.")

if len(runs) == 2 and all(r[3] == "Converged" for r in runs):
    n_it, f_it = len(runs[0][1]), len(runs[1][1])
    st.info(f"Newton took **{n_it}** iterations; fixed-point took **{f_it}**. "
            f"Newton's step adapts using f″; fixed-point's constant α gives only linear convergence.")

st.subheader("Graphs")
g1, g2 = st.columns(2)
with g1:
    st.pyplot(plot_function(fnp, a, b, [(n, r, x) for n, r, x, _ in runs]))
with g2:
    st.pyplot(plot_errors([(n, r, x) for n, r, x, _ in runs]))
fp = [r for r in runs if r[0] == "Fixed-point"]
if fp:
    sgn = 1.0 if goal == "Maximum" else -1.0
    gfun = lambda v: v + sgn * alpha * np.asarray(sp.lambdify(X, f1_expr, "numpy")(v), dtype=float) * np.ones_like(v)
    st.pyplot(plot_cobweb(gfun, fp[0][1], fp[0][2], a, b))
    try:
        gp = abs(1 + sgn * alpha * f2m(fp[0][2]))
        st.caption(f"|g′(x*)| = |1 {'+' if sgn > 0 else '−'} α·f″(x*)| = {gp:.4f} → "
                   + ("< 1, so fixed-point converges locally." if gp < 1 else "≥ 1, so fixed-point will not converge to this point."))
    except Exception:  # noqa: BLE001
        pass

st.subheader("Iteration tables")
tabs = st.tabs([r[0] for r in runs])
for tab, (name, rows, _, _) in zip(tabs, runs):
    with tab:
        df = to_df(rows)
        st.dataframe(df, width="stretch", hide_index=True)
        st.download_button("Download CSV", df.to_csv(index=False), f"{name.lower().replace(' ', '_')}_iterations.csv")
