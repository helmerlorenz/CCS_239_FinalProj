"""Optimum Finder: Newton-Raphson vs fixed-point iteration (Streamlit app).

Both methods solve f'(x) = 0 to locate a minimum or maximum of f on [a, b]:
    Newton-Raphson:  x_new = x - f'(x) / f''(x)
    Fixed-point:     x_new = x -/+ alpha * f'(x)    (minus for a minimum, plus for a maximum)
"""
import html as html_lib
import math
import re
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor, implicit_multiplication_application, parse_expr,
    standard_transformations,
)


# ---- Examples and symbolic setup ---------------------------------------------
# Each example: formula, interval [a, b], start x0, stride alpha, goal, axis labels, description.
PRESETS = {
    "Cheapest soup can": dict(
        expr="2*pi*x^2 + 2000/x", a=1.0, b=15.0, x0=3.0, alpha=0.01, goal="Minimum",
        xname="radius r (cm)", yname="metal used (cm²)",
        story="A can must hold 1 litre (1000 cm³). A fat can wastes metal on the lid, a tall skinny can wastes it on "
              "the side. Somewhere in between is the radius that uses the <b>least metal</b>."),
    "Best production for profit": dict(
        expr="-0.02*x^3 + 3*x^2 - 50*x - 200", a=0.0, b=120.0, x0=70.0, alpha=0.1, goal="Maximum",
        xname="units produced", yname="profit ($)",
        story="Making more units earns more, until crowded machines and overtime eat the gains. "
              "Where is profit <b>highest</b>?"),
    "Highest point of a thrown ball": dict(
        expr="-4.9*x^2 + 20*x + 1.5", a=0.0, b=5.0, x0=0.5, alpha=0.05, goal="Maximum",
        xname="time t (s)", yname="height (m)",
        story="A ball leaves your hand 1.5 m up at 20 m/s. At what moment is it at its <b>peak</b>? "
              "(A pure parabola, so watch Newton solve it in a single jump.)"),
    "Two valleys (start point matters)": dict(
        expr="x^4 - 4*x^2 + x", a=-3.0, b=3.0, x0=2.0, alpha=0.02, goal="Minimum",
        xname="x", yname="f(x)",
        story="A landscape with <b>two valleys</b> and a hill between them. Which valley you land in depends on "
              "where you start. Try x₀ = -2, then x₀ = 0.8."),
    "Wavy curve": dict(
        expr="cos(x) + x^2/10", a=-5.0, b=5.0, x0=2.0, alpha=0.2, goal="Minimum",
        xname="x", yname="f(x)",
        story="A wave riding on a bowl: it has a hill at the centre and valleys on either side. "
              "A good test for functions that are not polynomials."),
    "My own function": dict(
        expr="x^4 - 3*x^3 + 2", a=-2.0, b=4.0, x0=3.0, alpha=0.02, goal="Minimum",
        xname="x", yname="f(x)",
        story="Type any formula (or polynomial coefficients) below. Try things like <span class='eq'>sin(x) + x^2/5</span> "
              "or <span class='eq'>exp(x) - 3*x</span>."),
}

# SymPy symbol and parser options: '^' as power, implicit multiplication, constants e, pi, ln.
X = sp.Symbol("x")
TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)
LOCALS = {"x": X, "e": sp.E, "pi": sp.pi, "ln": sp.log}


# ---- Helpers -----------------------------------------------------------------
def fmt(v, digits=6):
    """Format v to `digits` significant digits; None -> dash, non-finite -> 'undefined'."""
    if v is None:
        return "—"
    try:
        if not math.isfinite(v):
            return "undefined"
    except TypeError:
        return str(v)
    return f"{v:.{digits}g}"


def poly_from_coeffs(text):
    """Polynomial from comma-separated coefficients, highest power first ('1, -3, 0, 2' = x^3 - 3x^2 + 2)."""
    parts = [c.strip() for c in text.replace(";", ",").split(",") if c.strip()]
    if not parts:
        raise ValueError("Enter at least one coefficient.")
    coeffs = [sp.nsimplify(c) for c in parts]
    n = len(coeffs) - 1
    return sum(c * X ** (n - i) for i, c in enumerate(coeffs))


def expr_from_text(text):
    """Parse a formula in x; reject other symbols and constant expressions."""
    expr = parse_expr(text, local_dict=LOCALS, transformations=TRANSFORMS)
    extra = expr.free_symbols - {X}
    if extra:
        raise ValueError(f"Only the variable x is allowed (found: {', '.join(map(str, extra))}).")
    if not expr.free_symbols:
        raise ValueError("The function must contain x.")
    return sp.sympify(expr)


def scalar_fn(expr):
    """Lambdify to a scalar function that returns nan on math errors (overflow, domain, division by zero)."""
    fn = sp.lambdify(X, expr, "math")

    def g(v):
        try:
            out = fn(v)
            return float(out)
        except (OverflowError, ZeroDivisionError, ValueError, TypeError):
            return float("nan")
    return g


def array_fn(expr):
    """Lambdify to a vectorised function; nan where undefined, complex values with ~0 imaginary part kept real."""
    fn = sp.lambdify(X, expr, "numpy")

    def g(v):
        v = np.asarray(v, dtype=float)
        with np.errstate(all="ignore"):
            try:
                out = np.asarray(fn(v))
            except Exception:  # noqa: BLE001
                return np.full_like(v, np.nan)
        if np.iscomplexobj(out):
            out = np.where(np.abs(out.imag) < 1e-12, out.real, np.nan)
        return np.asarray(out, dtype=float) * np.ones_like(v)
    return g


def kind_of(d2):
    """Second-derivative test: 'min' if f'' > 1e-9, 'max' if f'' < -1e-9, otherwise 'flat'; 'unknown' if not finite."""
    if d2 is None or not math.isfinite(d2):
        return "unknown"
    if d2 > 1e-9:
        return "min"
    if d2 < -1e-9:
        return "max"
    return "flat"


# Labels for the second-derivative test result.
KIND_TXT = {"min": "local minimum", "max": "local maximum", "flat": "flat spot (inconclusive)", "unknown": "undetermined"}


# ---- Methods -----------------------------------------------------------------
# Both return (rows, x, code, msg).
# row  = (n, x_n, f(x_n), f'(x_n), f''(x_n), x_(n+1), |x_(n+1) - x_n|)
# code = 'converged' | 'maxiter' | 'diverged' | 'failed'; msg is the matching sentence.
def newton(f, f1, f2, x0, tol, max_iter):
    """Newton-Raphson on f'(x) = 0: x_new = x - f'(x) / f''(x)."""
    rows, x = [], float(x0)
    code, msg = "maxiter", f"Did not reach the tolerance within {max_iter} iterations."
    for n in range(int(max_iter)):
        fx, d1, d2 = f(x), f1(x), f2(x)
        # undefined value: stop
        if not all(math.isfinite(v) for v in (fx, d1, d2)):
            code, msg = "failed", f"The function or its derivatives are undefined at x = {fmt(x)}."
            break
        # f'' ~ 0: Newton step undefined
        if abs(d2) < 1e-12:
            rows.append((n, x, fx, d1, d2, float("nan"), float("nan")))
            code, msg = "failed", "Curvature f″(x) is ≈ 0, so Newton's step would divide by zero."
            break
        # Newton step
        x_new = x - d1 / d2
        step = abs(x_new - x)
        rows.append((n, x, fx, d1, d2, x_new, step))
        x = x_new
        # converged: step below tolerance
        if step < tol:
            code, msg = "converged", "Steps became smaller than the tolerance."
            break
        # diverged
        if abs(x) > 1e12:
            code, msg = "diverged", "The iterates flew off towards infinity."
            break
    return rows, x, code, msg


def fixed_point(f, f1, f2, x0, tol, max_iter, alpha, maximize):
    """Fixed-point iteration x_new = x + s * alpha * f'(x), with s = +1 for a maximum and -1 for a minimum."""
    # s: ascend for a maximum, descend for a minimum
    sign = 1.0 if maximize else -1.0
    rows, x = [], float(x0)
    code, msg = "maxiter", f"Did not reach the tolerance within {max_iter} iterations."
    for n in range(int(max_iter)):
        fx, d1 = f(x), f1(x)
        if not (math.isfinite(fx) and math.isfinite(d1)):
            code, msg = "failed", f"The function or its slope is undefined at x = {fmt(x)}."
            break
        # g(x) = x + s * alpha * f'(x)
        x_new = x + sign * alpha * d1
        step = abs(x_new - x)
        rows.append((n, x, fx, d1, f2(x), x_new, step))
        x = x_new
        # converged: step below tolerance
        if step < tol:
            code, msg = "converged", "Steps became smaller than the tolerance."
            break
        # diverged (alpha too large)
        if abs(x) > 1e12 or not math.isfinite(x):
            code, msg = "diverged", "The iterates flew off towards infinity (α is probably too large)."
            break
    return rows, x, code, msg


# Iteration table columns, in row order.
COLS = ["n", "x_n", "f(x_n)", "f'(x_n)", "f''(x_n)", "x_(n+1)", "step |Δx|"]


def to_df(rows):
    return pd.DataFrame(rows, columns=COLS)


def find_stationary(f1_np, f1, f2, f, a, b, n=3000):
    """Reference scan: find sign changes of f' on [a, b] (n samples), refine each by bisection, classify with f''."""
    # sample f' on a grid
    xs = np.linspace(a, b, n)
    ys = f1_np(xs)
    found = []
    for i in range(n - 1):
        y0, y1 = ys[i], ys[i + 1]
        if not (np.isfinite(y0) and np.isfinite(y1)):
            continue
        if y0 == 0.0:
            r = xs[i]
        # sign change of f' between neighbouring samples
        elif y0 * y1 < 0:
            lo, hi = xs[i], xs[i + 1]
            # bisection on f'
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                ym = f1(mid)
                if not math.isfinite(ym):
                    break
                if f1(lo) * ym <= 0:
                    hi = mid
                else:
                    lo = mid
            r = 0.5 * (lo + hi)
            # discard jumps across discontinuities (e.g. tan x)
            if not abs(f1(r)) < 1e-5 * (1 + abs(y0) + abs(y1)):
                continue
        else:
            continue
        # skip duplicates
        if found and abs(r - found[-1]["x"]) < (b - a) * 1e-6:
            continue
        found.append(dict(x=float(r), fx=f(r), kind=kind_of(f2(r))))
    return found


# ---- Charts ------------------------------------------------------------------
def y_window(ys):
    """Y-axis range from the 0.5 to 99.5 percentile of the values, padded by 12%."""
    ys = ys[np.isfinite(ys)]
    if ys.size == 0:
        return None
    lo, hi = np.percentile(ys, [0.5, 99.5])
    pad = (hi - lo) * 0.12 or 1.0
    return [float(lo - pad), float(hi + pad)]


def add_landmarks(fig, landmarks):
    """Add valley / hilltop markers from the reference scan."""
    seen = set()
    for lm in landmarks:
        name, col, sym = LANDMARK_STYLE[lm["kind"]]
        fig.add_trace(go.Scatter(
            x=[lm["x"]], y=[lm["fx"]], mode="markers", name=name, legendgroup=name,
            showlegend=name not in seen, marker=dict(symbol=sym, size=13, color=col, line=dict(color="white", width=1.5)),
            hovertemplate=f"{name}<br>x = %{{x:.5g}}<br>f = %{{y:.5g}}<extra></extra>"))
        seen.add(name)


def main_figure(f_np, a, b, runs, landmarks, xt, yt):
    """f(x), reference landmarks, each method's path and final answer."""
    xs = np.linspace(a, b, 700)
    ys = f_np(xs)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name="f(x)", line=dict(color=NAVY, width=3)))
    add_landmarks(fig, landmarks)
    for r in runs:
        col = COLORS[r["name"]]
        pts = [row[1] for row in r["rows"]] + [r["xstar"]]
        fvals = [row[2] for row in r["rows"]] + [float(f_np(np.array([r["xstar"]]))[0])]
        keep = [(p, v) for p, v in zip(pts, fvals) if a <= p <= b and math.isfinite(v)]
        if keep:
            fig.add_trace(go.Scatter(
                x=[k[0] for k in keep], y=[k[1] for k in keep], mode="lines+markers", name=f"{r['name']} path",
                line=dict(color=col, width=1.4, dash="dot"), marker=dict(size=7, color=col),
                text=[f"iteration {i}" for i in range(len(keep))],
                hovertemplate="%{text}<br>x = %{x:.6g}<br>f = %{y:.6g}<extra></extra>"))
        if a <= r["xstar"] <= b:
            fy = float(f_np(np.array([r["xstar"]]))[0])
            fig.add_trace(go.Scatter(
                x=[r["xstar"]], y=[fy], mode="markers", name=f"{r['name']} answer",
                marker=dict(symbol="star", size=22, color=col, line=dict(color=NAVY, width=1.5)),
                hovertemplate=f"{r['name']} answer<br>x* = %{{x:.8g}}<br>f = %{{y:.8g}}<extra></extra>"))
    yw = y_window(ys)
    if yw:
        fig.update_yaxes(range=yw)
    fig.update_xaxes(range=[a, b])
    return style(fig, xt, yt, 470)


def step_figure(f_np, a, b, run, k, landmarks, xt, yt, alpha, maximize):
    """Iteration k of one method: tangent at x_k and, for Newton, the quadratic model whose stationary point is x_(k+1)."""
    rows = run["rows"]
    n, x, fx, d1, d2, x_new, _ = rows[k]
    col = COLORS[run["name"]]
    xs = np.linspace(a, b, 700)
    ys = f_np(xs)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name="f(x)", line=dict(color=NAVY, width=3)))
    add_landmarks(fig, landmarks)
    past = rows[:k]
    if past:
        fig.add_trace(go.Scatter(x=[r[1] for r in past], y=[r[2] for r in past], mode="markers", name="earlier steps",
                                 marker=dict(size=8, color=col, opacity=0.35)))
    w = (b - a) * 0.22
    # tangent at x_k: f + f'(t - x_k)
    t = np.linspace(x - w, x + w, 80)
    fig.add_trace(go.Scatter(x=t, y=fx + d1 * (t - x), mode="lines", name="tangent (slope here)",
                             line=dict(color=GOLD, width=3)))
    if run["name"] == "Newton-Raphson" and math.isfinite(x_new):
        t2 = np.linspace(a, b, 500)
        # Newton's quadratic model: f + f'(t - x_k) + f''/2 (t - x_k)^2
        q = fx + d1 * (t2 - x) + 0.5 * d2 * (t2 - x) ** 2
        fig.add_trace(go.Scatter(x=t2, y=q, mode="lines", name="Newton's parabola model",
                                 line=dict(color=col, width=2.5, dash="dash")))
    fig.add_trace(go.Scatter(x=[x], y=[fx], mode="markers", name="you are here",
                             marker=dict(size=16, color=col, line=dict(color=NAVY, width=2))))
    yw = y_window(ys)
    if math.isfinite(x_new):
        fxn = float(f_np(np.array([x_new]))[0])
        if math.isfinite(fxn):
            fig.add_trace(go.Scatter(x=[x_new], y=[fxn], mode="markers", name="next position",
                                     marker=dict(size=15, symbol="circle-open", color=col, line=dict(width=3, color=col))))
        if yw:
            yb = yw[0] + 0.06 * (yw[1] - yw[0])
            fig.add_annotation(x=x_new, y=yb, ax=x, ay=yb, xref="x", yref="y", axref="x", ayref="y",
                               showarrow=True, arrowhead=3, arrowwidth=4, arrowsize=1.2, arrowcolor=col)
    if yw:
        fig.update_yaxes(range=yw)
    fig.update_xaxes(range=[a, b])
    return style(fig, xt, yt, 470)


def explain_step(run, k, alpha, maximize, goal_word, xname):
    """Text description of iteration k for the chosen method (slope, curvature, step)."""
    n, x, fx, d1, d2, x_new, step = run["rows"][k]
    slope_txt = ("tilts <b>downhill to the right</b>" if d1 < 0 else "tilts <b>uphill to the right</b>") if abs(d1) > 1e-12 else "is <b>flat</b>"
    if run["name"] == "Newton-Raphson":
        if not math.isfinite(x_new):
            return (f"<b>Iteration {n}.</b> Curvature f″ ≈ 0 here, so the parabola model is a straight line "
                    "and Newton has no bottom (or top) to jump to. The method stops.")
        shape = ("<b>bowl-shaped</b> (curving up), so Newton aims for the <b>bottom of the bowl</b>" if d2 > 0
                 else "<b>hill-shaped</b> (curving down), so Newton aims for the <b>top of the hill</b>")
        warn = ""
        if (d2 > 0 and goal_word == "maximum") or (d2 < 0 and goal_word == "minimum"):
            warn = (f"<br>Caution: You want a {goal_word}, but the ground here is {'bowl' if d2 > 0 else 'hill'}-shaped, "
                    "so this jump heads for the wrong kind of flat spot. This is Newton's classic trap.")
        return (f"<b>Iteration {n}.</b> At {xname} = <span class='eq'>{fmt(x)}</span> the height is {fmt(fx)}. "
                f"The slope is <span class='eq'>{fmt(d1)}</span>, meaning the ground {slope_txt}. "
                f"The curvature is <span class='eq'>{fmt(d2)}</span>: the ground is {shape}. "
                f"Newton jumps by −slope/curvature = <span class='eq'>{fmt(-d1 / d2)}</span> "
                f"to <span class='eq'>{fmt(x_new)}</span>.{warn}")
    direction = "uphill (towards a peak)" if maximize else "downhill (towards a valley)"
    return (f"<b>Iteration {n}.</b> At {xname} = <span class='eq'>{fmt(x)}</span> the height is {fmt(fx)}. "
            f"The slope is <span class='eq'>{fmt(d1)}</span>, so the ground {slope_txt}. "
            f"With stride α = {fmt(alpha)}, the step is {'+' if maximize else '−'}α × slope = "
            f"<span class='eq'>{fmt(x_new - x)}</span>, moving {direction} to <span class='eq'>{fmt(x_new)}</span>. "
            "A steep slope means a big step and a gentle slope a small one, so steps shrink as you near the flat spot.")


def convergence_figure(runs):
    """Step size per iteration (log scale)."""
    fig = go.Figure()
    for r in runs:
        steps = [row[6] for row in r["rows"] if row[6] == row[6] and row[6] > 0]
        if steps:
            fig.add_trace(go.Scatter(x=list(range(1, len(steps) + 1)), y=steps, mode="lines+markers", name=r["name"],
                                     line=dict(color=COLORS[r["name"]], width=3), marker=dict(size=7)))
    fig.update_yaxes(type="log", exponentformat="power")
    return style(fig, "iteration", "size of each step (log scale, lower = closer)", 400)


def cobweb_figure(f1m, a, b, x0, alpha, maximize, rows, xt):
    """Cobweb of g(x) = x -/+ alpha f'(x) against y = x (first 40 iterations)."""
    sign = 1.0 if maximize else -1.0
    xs = np.linspace(a, b, 500)
    gy = np.array([x + sign * alpha * f1m(x) if math.isfinite(f1m(x)) else np.nan for x in xs])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=xs, mode="lines", name="y = x (the diagonal)", line=dict(color=GREY, dash="dash")))
    fig.add_trace(go.Scatter(x=xs, y=gy, mode="lines", name="y = g(x)", line=dict(color=FIXED_C, width=3)))
    px, py = [], []
    for r in rows[:40]:
        px += [r[1], r[1], r[5]]
        py += [r[1], r[5], r[5]]
    if px:
        fig.add_trace(go.Scatter(x=px, y=py, mode="lines+markers", name="the walk", line=dict(color=NEWTON_C, width=1.5),
                                 marker=dict(size=4)))
    lo, hi = a, b
    fig.update_xaxes(range=[lo, hi])
    fig.update_yaxes(range=[lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo)])
    return style(fig, f"input {xt}", "output g(input)", 400)


# ---- Report and Excel export -------------------------------------------------
def md_inline_to_html(s):
    """Escape text and convert **bold** to <b>."""
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html_lib.escape(s, quote=False))


def report_to_markdown(title, bottom, sections):
    """Report as Markdown."""
    out = [f"# {title}", "", f"> **Bottom line:** {bottom}", ""]
    for head, items in sections:
        out += [f"## {head}", ""]
        out += [f"- {it}" for it in items]
        out.append("")
    return "\n".join(out)


def report_to_html(title, bottom, sections):
    """Report as a standalone HTML page."""
    body = "".join(
        f"<h2>{html_lib.escape(h)}</h2><ul>" + "".join(f"<li>{md_inline_to_html(i)}</li>" for i in items) + "</ul>"
        for h, items in sections)
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>{html_lib.escape(title)}</title>
<style>body{{font-family:Segoe UI,Helvetica,Arial,sans-serif;max-width:820px;margin:32px auto;color:#1B2A41;line-height:1.55;padding:0 18px}}
h1{{border-bottom:4px solid #F5B700;padding-bottom:8px}}h2{{color:#12A4A4;margin-top:28px}}
.bl{{background:#FFF8E1;border-left:6px solid #F5B700;padding:12px 16px;border-radius:8px;font-size:1.05rem}}
li{{margin:6px 0}}</style></head><body><h1>{html_lib.escape(title)}</h1>
<div class="bl"><b>Bottom line:</b> {md_inline_to_html(bottom)}</div>{body}</body></html>"""


def build_report(c):
    """Build (title, bottom_line, sections) from the run context c."""
    goal_word = c["goal"].lower()
    runs, lm = c["runs"], c["landmarks"]
    xn, yn = c["xname"], c["yname"]
    sections = []

    # 1-2: problem and settings
    sections.append(("1. The problem", [
        f"We searched for the **{goal_word}** of f(x) = {sp.sstr(c['f_expr'])} for {xn} between {fmt(c['a'])} and {fmt(c['b'])}.",
        "Both methods work by hunting for a point where the slope is zero, because the top of a hill and the bottom of a "
        "valley are both perfectly flat.",
    ]))
    sections.append(("2. Settings used", [
        f"Starting guess x₀ = {fmt(c['x0'])}; tolerance = {c['tol']:.0e}; maximum iterations = {c['max_iter']}.",
        *([f"Fixed-point stride α = {fmt(c['alpha'])}."] if any(r['name'] == 'Fixed-point' for r in runs) else []),
    ]))

    # 3: result per method; flag a stationary point of the wrong type
    found = []
    for r in runs:
        d2 = c["f2m"](r["xstar"])
        kind = kind_of(d2)
        r["kind"] = kind
        fx = c["fm"](r["xstar"])
        found.append(
            f"**{r['name']}** stopped at {xn} = **{fmt(r['xstar'], 8)}** after **{len(r['rows'])} iterations** "
            f"({'converged' if r['code'] == 'converged' else r['msg']}). There, f = {fmt(fx, 8)} and the curvature is "
            f"{fmt(d2)}, so it is a **{KIND_TXT[kind]}**.")
        want = "min" if c["goal"] == "Minimum" else "max"
        if r["code"] == "converged" and kind in ("min", "max") and kind != want:
            found.append(f"Caution: {r['name']} converged to a {KIND_TXT[kind]}, but you asked for a {goal_word}. "
                         "Try a different starting guess or use the marked valleys/hill tops as a guide.")
    sections.append(("3. What each method found", found))

    # 4: comparison of the converged methods
    conv = [r for r in runs if r["code"] == "converged"]
    head = []
    if len(runs) == 2 and len(conv) == 2:
        n_it, f_it = len(runs[0]["rows"]), len(runs[1]["rows"])
        faster = runs[0]["name"] if n_it < f_it else runs[1]["name"]
        if n_it == f_it:
            head.append(f"Both methods needed the same number of iterations ({n_it}).")
        else:
            ratio = max(n_it, f_it) / max(1, min(n_it, f_it))
            head.append(f"**{faster}** was faster: {min(n_it, f_it)} vs {max(n_it, f_it)} iterations (about {ratio:.1f}× fewer).")
        gap = abs(runs[0]["xstar"] - runs[1]["xstar"])
        head.append("The two answers agree to within " + (f"{gap:.1e}." if gap > 0 else "machine precision.")
                    if gap < 1e-4 else f"The methods ended in **different places** ({fmt(runs[0]['xstar'])} vs "
                    f"{fmt(runs[1]['xstar'])}), which means they found different flat spots from the same start.")
        head.append("Newton uses the curvature to size each step, which gives very fast (quadratic) convergence near the answer. "
                    "Fixed-point uses a constant stride, so it improves by a roughly constant fraction each time (linear convergence).")
    elif len(runs) == 2:
        for r in runs:
            if r["code"] != "converged":
                head.append(f"**{r['name']}** did not converge: {r['msg']}")
    else:
        head.append("Only one method was selected, so there is nothing to compare. Select both for a head-to-head.")
    sections.append(("4. Head-to-head", head))

    # 5: compare with the best candidate from the reference scan
    # (stationary points of the goal's type plus both interval endpoints)
    trust = []
    cands = [dict(x=l["x"], fx=l["fx"], kind=l["kind"], where="a stationary point") for l in lm
             if l["kind"] == ("min" if c["goal"] == "Minimum" else "max")]
    for e in (c["a"], c["b"]):
        v = c["fm"](e)
        if math.isfinite(v):
            cands.append(dict(x=e, fx=v, kind="edge", where="an edge of your interval"))
    if cands and conv:
        best = (min if c["goal"] == "Minimum" else max)(cands, key=lambda d: d["fx"])
        r0 = conv[0]
        fr = c["fm"](r0["xstar"])
        if abs(fr - best["fx"]) <= 1e-6 * (1 + abs(best["fx"])):
            trust.append(f"Verified: The result matches the best {goal_word} we can find in [{fmt(c['a'])}, {fmt(c['b'])}] "
                         f"(an independent scan of the whole interval agrees).")
        else:
            trust.append(f"Caution: A better {goal_word} exists in your interval: f = {fmt(best['fx'])} at {xn} = {fmt(best['x'])} "
                         f"({best['where']}). The methods found a local answer; start closer to that spot to reach it.")
            if best["kind"] == "edge":
                trust.append("The best value is at the edge of the window, so the function may keep improving beyond it. "
                             "Widen the interval to check.")
    if lm:
        trust.append("Flat spots found by the scan: " + "; ".join(
            f"{xn} = {fmt(l['x'], 5)} ({KIND_TXT[l['kind']]})" for l in lm) + ".")
    else:
        trust.append("The scan found no flat spots inside the interval, so any answer here is probably heading out of the window.")
    sections.append(("5. Can we trust it?", trust))

    # 6: fixed-point stability: |g'(x*)| = |1 -/+ alpha f''(x*)| < 1;
    # best alpha = 1/|f''|, divergence above 2/|f''|
    fp = next((r for r in runs if r["name"] == "Fixed-point"), None)
    if fp is not None:
        d2 = c["f2m"](fp["xstar"])
        stab = []
        if math.isfinite(d2) and abs(d2) > 1e-12:
            gp = 1 + (c["alpha"] * d2 if c["goal"] == "Maximum" else -c["alpha"] * d2)
            stab.append(f"Each fixed-point step multiplies the remaining error by about |g′(x*)| = **{abs(gp):.3f}** "
                        + ("(below 1, so it converges; smaller is faster)." if abs(gp) < 1 else "(1 or more, so it cannot converge to this point)."))
            stab.append(f"The best stride for this answer is about α ≈ **{fmt(1 / abs(d2), 3)}** (this is exactly what Newton does "
                        f"automatically). Strides above **{fmt(2 / abs(d2), 3)}** will overshoot and diverge.")
        sections.append(("6. Is your stride α sensible?", stab))

    # 7-8: summary sentence and suggestions
    if conv:
        r0 = conv[0]
        plain = (f"For the {goal_word}, {xn} ≈ **{fmt(r0['xstar'], 6)}**, giving {yn} ≈ **{fmt(c['fm'](r0['xstar']), 6)}**.")
    else:
        plain = "Neither method converged with these settings; see the suggestions below."
    sections.append(("7. In plain words", [
        plain,
        "Think of it as walking in fog to a flat spot: Newton feels the slope **and** how the ground curves, so it jumps "
        "almost straight there; fixed-point only feels the slope, so it takes steady, shrinking strides.",
    ]))
    tips = []
    if any(r["code"] != "converged" for r in runs):
        tips.append("Not converged? Try a starting guess near a marked valley/hill, lower α for fixed-point, or raise the iteration limit.")
    tips.append("Change x₀ and re-run: for functions with several valleys the answer depends on where you start.")
    tips.append("Use the Compare tab experiments to see how α and the starting point change the outcome.")
    sections.append(("8. Next steps", tips))

    if conv:
        best_run = conv[0]
        bottom = (f"The {goal_word} is at {xn} ≈ {fmt(best_run['xstar'], 6)} with {yn} ≈ "
                  f"{fmt(c['fm'](best_run['xstar']), 6)}; "
                  + (f"{runs[0]['name']} and {runs[1]['name']} needed {len(runs[0]['rows'])} and {len(runs[1]['rows'])} iterations respectively."
                     if len(runs) == 2 and len(conv) == 2 else f"{best_run['name']} needed {len(best_run['rows'])} iterations."))
    else:
        bottom = "No method converged with the current settings. See the suggestions in Next steps."
    return "Optimum Finder: Summary Report", bottom, sections


XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def build_xlsx(c, title, bottom, sections):
    """Workbook with a Summary sheet, one sheet per method (table + two charts) and a Report sheet; returns the file bytes."""
    # imported here so the app still runs without openpyxl
    from io import BytesIO
    from openpyxl import Workbook
    from openpyxl.chart import LineChart, Reference
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    hdr_fill = PatternFill("solid", fgColor="0B4F3A")
    hdr_font = Font(bold=True, color="FFFFFF")
    band = PatternFill("solid", fgColor="F1F8F5")
    thin = Side(style="thin", color="D5E5DD")
    box = Border(left=thin, right=thin, top=thin, bottom=thin)

    # Excel cannot store nan/inf: write empty cells
    def clean(v):
        if v is None:
            return None
        try:
            return float(v) if math.isfinite(v) else None
        except TypeError:
            return v

    # Summary sheet
    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    ws["A1"] = "Optimum Finder: iteration export"
    ws["A1"].font = Font(bold=True, size=16, color="0B2B22")
    info = [("Function f(x)", sp.sstr(c["f_expr"])), ("Goal", c["goal"]), ("Interval [a, b]", f"[{fmt(c['a'])}, {fmt(c['b'])}]"),
            ("Starting guess x0", c["x0"]), ("Fixed-point stride alpha", c["alpha"]), ("Tolerance", c["tol"]),
            ("Max iterations", c["max_iter"])]
    for i, (k, v) in enumerate(info, start=3):
        ws.cell(i, 1, k).font = Font(bold=True)
        ws.cell(i, 2, v).alignment = Alignment(horizontal="left")
    r0 = 3 + len(info) + 1
    for j, h in enumerate(["Method", "Iterations", "Answer x*", "f(x*)", "Type", "Status"], start=1):
        cell = ws.cell(r0, j, h)
        cell.fill, cell.font, cell.border = hdr_fill, hdr_font, box
    for i, r in enumerate(c["runs"], start=r0 + 1):
        vals = [r["name"], len(r["rows"]), clean(r["xstar"]), clean(c["fm"](r["xstar"])),
                KIND_TXT[kind_of(c["f2m"](r["xstar"]))], r["code"].replace("maxiter", "out of steps")]
        for j, v in enumerate(vals, start=1):
            cell = ws.cell(i, j, v)
            cell.border = box
            if j in (3, 4):
                cell.number_format = "0.0000000000"
    rb = r0 + len(c["runs"]) + 2
    ws.cell(rb, 1, "Bottom line").font = Font(bold=True)
    ws.cell(rb + 1, 1, re.sub(r"\*\*", "", bottom)).alignment = Alignment(wrap_text=True, vertical="top")
    ws.merge_cells(start_row=rb + 1, start_column=1, end_row=rb + 1, end_column=6)
    ws.row_dimensions[rb + 1].height = 48
    for col, w in zip("ABCDEF", [26, 16, 18, 18, 26, 16]):
        ws.column_dimensions[col].width = w

    # one sheet per method: table and two charts
    for r in c["runs"]:
        sh = wb.create_sheet(r["name"][:31])
        for j, h in enumerate(COLS, start=1):
            cell = sh.cell(1, j, h)
            cell.fill, cell.font, cell.border = hdr_fill, hdr_font, box
            cell.alignment = Alignment(horizontal="center")
        for i, row in enumerate(r["rows"], start=2):
            for j, v in enumerate(row, start=1):
                cell = sh.cell(i, j, clean(v) if j > 1 else int(v))
                cell.border = box
                if i % 2 == 1:
                    cell.fill = band
                if j in (2, 3, 4, 5, 6):
                    cell.number_format = "0.0000000000"
                elif j == 7:
                    cell.number_format = "0.00E+00"
        for j in range(1, len(COLS) + 1):
            sh.column_dimensions[get_column_letter(j)].width = 18
        sh.freeze_panes = "A2"
        n = len(r["rows"])
        if n >= 2:
            cats = Reference(sh, min_col=1, min_row=2, max_row=n + 1)
            ch1 = LineChart()
            ch1.title, ch1.height, ch1.width = "Position x_n by iteration", 7.5, 14
            ch1.add_data(Reference(sh, min_col=2, min_row=1, max_row=n + 1), titles_from_data=True)
            ch1.set_categories(cats)
            ch1.x_axis.title, ch1.y_axis.title = "iteration", "x_n"
            sh.add_chart(ch1, "I2")
            ch2 = LineChart()
            ch2.title, ch2.height, ch2.width = "Step size (log scale)", 7.5, 14
            ch2.add_data(Reference(sh, min_col=7, min_row=1, max_row=n + 1), titles_from_data=True)
            ch2.set_categories(cats)
            ch2.y_axis.scaling.logBase = 10
            ch2.x_axis.title, ch2.y_axis.title = "iteration", "step |dx|"
            sh.add_chart(ch2, "I19")

    # Report sheet
    rs = wb.create_sheet("Report")
    rs["A1"] = title
    rs["A1"].font = Font(bold=True, size=14)
    rs["A2"] = "Bottom line: " + re.sub(r"\*\*", "", bottom)
    rs["A2"].alignment = Alignment(wrap_text=True, vertical="top")
    row = 4
    for head, items in sections:
        rs.cell(row, 1, head).font = Font(bold=True, color="0B4F3A")
        row += 1
        for it in items:
            rs.cell(row, 1, "• " + re.sub(r"\*\*", "", it)).alignment = Alignment(wrap_text=True, vertical="top")
            rs.row_dimensions[row].height = 15 * (1 + len(it) // 110)
            row += 1
        row += 1
    rs.column_dimensions["A"].width = 120
    rs.row_dimensions[2].height = 34
    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()


# ---- Page --------------------------------------------------------------------
def main():
    # Streamlit reruns main() on every interaction; widget values persist in st.session_state.
    st.set_page_config(page_title="Optimum Finder", page_icon="📈", layout="wide")
    apply_styling()

    guide = st.toggle("Show guidance tips", value=True, help="Turn off once you are comfortable with the app.")
    tab_learn, tab_setup, tab_watch, tab_compare, tab_report = st.tabs(
        ["Learn the basics", "Set up & run", "Watch it think", "Compare methods", "Summary report"])

    # Tab: Learn the basics
    with tab_learn:
        st.markdown("### What is this app for?")
        st.markdown(
            """<div class="analogy"><b>Picture this:</b> you are standing on a hilly field in thick fog. You want to reach the
<b>lowest point</b> (cheapest, shortest, least waste) or the <b>highest point</b> (most profit, peak height). You
can't see the whole field, but you can <i>feel the slope under your feet</i>.<br><br>
At the very bottom of a valley or the very top of a hill, the ground is <b>flat</b>: the slope is zero.
So <b>finding an optimum = finding where the slope is zero</b>. Both methods in this app are strategies for walking to that flat spot.</div>""",
            unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown('<div class="card gold"><h4>Cheapest can</h4>Which radius uses the <b>least metal</b> for a 1-litre can? '
                        'Minimise a cost.</div>', unsafe_allow_html=True)
        with c2:
            st.markdown('<div class="card gold"><h4>Best production level</h4>How many units make the <b>most profit</b> before '
                        'costs catch up? Maximise a gain.</div>', unsafe_allow_html=True)
        with c3:
            st.markdown('<div class="card gold"><h4>Peak of a throw</h4>At what time is a ball at its <b>highest</b>? '
                        'Maximise a height.</div>', unsafe_allow_html=True)

        # placeholder, filled below once the function is parsed ('with explorer_slot')
        explorer_slot = st.container()

        st.markdown("### Meet the two methods")
        m1, m2 = st.columns(2)
        with m1:
            st.markdown(
                """<div class="card newton"><h4>Newton-Raphson: the smart hiker</h4>
<span class="eq">x<sub>new</sub> = x − f′(x) / f″(x)</span><br><br>
Has a gadget that measures the <b>slope</b> <i>and</i> how sharply the ground <b>curves</b>. From that it sketches a
<b>parabola</b> that hugs the ground under its feet and <b>jumps straight to the parabola's flat spot</b>.<br><br>
<b>Strength:</b> Extremely fast near the answer (the number of correct digits roughly doubles each step).<br>
<b>Watch out:</b> Needs the curvature; if the ground is nearly straight it can fly off, and it can land on the <i>wrong kind</i> of flat spot
(a hilltop when you wanted a valley).</div>""", unsafe_allow_html=True)
        with m2:
            st.markdown(
                """<div class="card fixed"><h4>Fixed-point iteration: the steady walker</h4>
<span class="eq">x<sub>new</sub> = g(x) = x − α · f′(x)</span><br><br>
Only feels the <b>slope</b>. Always takes a stride proportional to steepness: steep means a big step, gentle means a small step.
The number <b>α</b> is the <b>stride length</b> you choose.<br><br>
<b>Strength:</b> Simple and safe when α is modest.<br>
<b>Watch out:</b> Slow (a steady fraction of the distance each time); stride too long and you overshoot the valley and bounce
back and forth, or even escape.</div>""", unsafe_allow_html=True)
        st.markdown(
            """<div class="tip"><b>The connection:</b> Newton is just fixed-point iteration where the stride is chosen
<i>cleverly and automatically</i>: α = 1 / f″(x). That is why the app lets you compare them: same goal, different strategy.</div>""",
            unsafe_allow_html=True)

        st.markdown("### What each input means")
        st.markdown(
            """
| Input | What it is | Everyday picture | Tip |
|---|---|---|---|
| **f(x)** | The thing you want to optimise, written as a formula | Metal used as a function of can radius | Use `^` for powers; `sin(x)`, `cos(x)`, `exp(x)`, `log(x)`, `sqrt(x)`, `pi` all work |
| **Left / right endpoint (a, b)** | The window of x-values you look at | The part of the field on your map | Used for the graphs and the "is it the best?" check |
| **Goal** | Find the lowest or the highest value | Valley or hilltop | Fixed-point walks downhill or uphill accordingly |
| **Starting guess x₀** | Where you begin walking | Where you land your parachute | With several valleys, the start decides which one you reach |
| **Stride α** | Fixed-point's step size | Length of your stride | Too long → overshoot. The Compare tab shows the sweet spot |
| **Tolerance** | How small a step counts as "arrived" | Stop when you move less than 1 mm | Smaller = more digits, more iterations |
| **Max iterations** | A safety stop | "Give up after 100 steps" | Raise it if fixed-point runs out of steps |
""")

        st.markdown("### How to read the results")
        r1, r2 = st.columns(2)
        with r1:
            st.markdown(
                """- **Iterations:** how many steps it took (fewer = faster).
- **x\\* (the answer):** the x where the slope is zero, i.e. where the optimum sits.
- **f(x\\*):** the best value itself (least metal, highest profit…).
- **Type:** *minimum* = valley (curvature > 0), *maximum* = hilltop (curvature < 0).
- **Status:** converged, out of steps, diverged or stopped.""")
        with r2:
            st.markdown(
                """- **Star on the graph:** each method's final answer.
- **Triangles ▼ ▲:** a separate scan of the whole interval marks every valley and hilltop, so you can check the methods.
- **Table:** every iteration, just like your Excel version.
- **Report tab:** the whole story in plain language, downloadable.""")

        with st.expander("Common pitfalls and what they teach you"):
            st.markdown(
                """- **Newton lands on a hilltop when you wanted a valley:** the start point was where the ground curves the wrong way. Pick x₀ nearer a valley.
- **Fixed-point bounces or explodes:** α is too big. Keep α below 2 / |f″(x\\*)| (the report tells you the number).
- **Fixed-point never finishes:** α is too small, so strides are tiny. Increase α or the iteration limit.
- **"Curvature ≈ 0":** Newton divides by f″, so it breaks on flat-curved spots such as the inflection of x³.
- **Different starts, different answers:** perfectly normal for functions with several valleys. Use the experiment in the Compare tab.""")

        with st.expander("Glossary"):
            st.markdown(
                """**Iteration:** one repeat of the update rule. **Converge:** the steps shrink and settle on an answer. **Diverge:** the steps blow up.
**Stationary point:** where f′(x) = 0 (valley, hilltop, or flat shoulder). **Minimiser/maximiser:** the x that gives the lowest/highest f.
**Curvature f″:** how quickly the slope itself changes: positive = bowl, negative = hill. **g(x):** the update rule in fixed-point iteration.
**Tolerance:** how small a step must be before we call it done.""")

    # Tab: Set up & run (inputs, calculation, results)
    with tab_setup:
        if "preset" not in st.session_state:
            st.session_state["preset"] = list(PRESETS)[0]


        # copy the selected example's values into the input widgets
        def apply_preset():
            p = PRESETS[st.session_state["preset"]]
            for k in ("expr", "a", "b", "x0", "alpha", "goal", "xname", "yname"):
                st.session_state[k] = p[k]


        if "expr" not in st.session_state:
            apply_preset()
        st.session_state.setdefault("coeffs", "1, -3, 0, 0, 2")
        st.session_state.setdefault("tol", 1e-8)
        st.session_state.setdefault("max_iter", 100)

        st.markdown('<div class="stephead"><span class="stepno">1</span>Choose a story or type your function</div>',
                    unsafe_allow_html=True)
        if guide:
            st.markdown('<div class="tip">Pick a ready-made story to explore instantly, or choose <b>My own function</b>. '
                        'Choosing a story fills in sensible settings for every step below.</div>', unsafe_allow_html=True)
        s1, s2 = st.columns([1, 1.25])
        with s1:
            st.selectbox("Example story", list(PRESETS), key="preset", on_change=apply_preset)
            input_mode = st.segmented_control("How do you want to enter f(x)?", ["Type a formula", "Polynomial coefficients"], default="Type a formula") or "Type a formula"
            if input_mode == "Type a formula":
                st.text_input("f(x) =", key="expr", help="Examples: x^3 - 6x^2 + 9x + 1, sin(x) + x^2/5, exp(x) - 3x, 2*pi*x^2 + 2000/x")
            else:
                st.text_input("Coefficients, highest power first", key="coeffs",
                              help="aₙ, aₙ₋₁, …, a₁, a₀. For example '1, -3, 0, 0, 2' means x⁴ − 3x³ + 2")
            with st.expander("Label your axes (optional, used in graphs and report)"):
                st.text_input("What is x?", key="xname")
                st.text_input("What is f(x)?", key="yname")
        try:
            # parse f(x); first and second derivatives via SymPy
            f_expr = poly_from_coeffs(st.session_state["coeffs"]) if input_mode == "Polynomial coefficients" \
                else expr_from_text(st.session_state["expr"])
            f1_expr, f2_expr = sp.diff(f_expr, X), sp.diff(f_expr, X, 2)
        except Exception as e:  # noqa: BLE001
            with s2:
                st.error(f"I couldn't read that function: {e}")
            st.stop()
        with s2:
            preset_story = PRESETS[st.session_state["preset"]]["story"]
            st.markdown(f'<div class="analogy">{preset_story}</div>', unsafe_allow_html=True)
            st.latex("f(x) = " + sp.latex(f_expr))
            st.latex("f'(x) = " + sp.latex(f1_expr) + r"\qquad f''(x) = " + sp.latex(f2_expr))
            try:
                if sp.Poly(f_expr, X).degree() >= 1:
                    st.caption("As polynomial coefficients: " + ", ".join(str(c) for c in sp.Poly(f_expr, X).all_coeffs()))
            except Exception:  # noqa: BLE001
                pass
            if guide:
                st.markdown('<div class="tip">The app differentiates your function automatically: f′ is the <b>slope</b> and f″ is the '
                            '<b>curvature</b>. You never type derivatives.</div>', unsafe_allow_html=True)

        st.markdown('<div class="stephead"><span class="stepno">2</span>Choose the window to look through</div>', unsafe_allow_html=True)
        if guide:
            st.markdown('<div class="tip">This is the range of x-values drawn on the graphs, and the range scanned to double-check '
                        'the answer. Pick a range that comfortably contains the interesting bumps.</div>', unsafe_allow_html=True)
        w1, w2, w3 = st.columns([1, 1, 2])
        with w1:
            st.number_input("Left endpoint a", key="a", format="%.4f")
        with w2:
            st.number_input("Right endpoint b", key="b", format="%.4f")

        st.markdown('<div class="stephead"><span class="stepno">3</span>Tell the methods where to start and how carefully to walk</div>',
                    unsafe_allow_html=True)
        if guide:
            st.markdown('<div class="tip"><b>Starting guess</b> = where you land. <b>Stride α</b> = fixed-point\'s step size (Newton chooses '
                        'its own). <b>Tolerance</b> = how tiny a step counts as "arrived".</div>', unsafe_allow_html=True)
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            st.segmented_control("Goal", ["Minimum", "Maximum"], key="goal",
                                 help="Valley (lowest value) or hilltop (highest value)?")
            which = st.multiselect("Methods to run", ["Newton-Raphson", "Fixed-point"], default=["Newton-Raphson", "Fixed-point"])
        with p2:
            st.number_input("Starting guess x₀", key="x0", format="%.4f", help="Where the walk begins.")
            st.number_input("Fixed-point stride α", key="alpha", format="%.5f", step=0.005, min_value=0.00001,
                            help="Step = α × slope. Too big overshoots; too small crawls.")
        with p3:
            st.select_slider("Tolerance", options=[10.0 ** -k for k in range(2, 13)], key="tol", format_func=lambda v: f"{v:.0e}",
                             help="Stop when a step is smaller than this.")
        with p4:
            st.slider("Max iterations", 10, 1000, key="max_iter", help="Safety stop so the app never loops forever.")

        a, b = float(st.session_state["a"]), float(st.session_state["b"])
        x0, alpha = float(st.session_state["x0"]), float(st.session_state["alpha"])
        tol, max_iter = float(st.session_state["tol"]), int(st.session_state["max_iter"])
        goal, xname, yname = (st.session_state.get("goal") or "Minimum"), st.session_state["xname"] or "x", st.session_state["yname"] or "f(x)"
        maximize = goal == "Maximum"
        goal_word = goal.lower()

        if a >= b:
            st.error("The left endpoint must be smaller than the right endpoint.")
            st.stop()
        if not which:
            st.warning("Select at least one method to run.")
            st.stop()

        # scalar and vectorised versions of f, f', f''
        fm, f1m, f2m = scalar_fn(f_expr), scalar_fn(f1_expr), scalar_fn(f2_expr)
        f_np, f1_np = array_fn(f_expr), array_fn(f1_expr)
        if not math.isfinite(fm(x0)):
            st.error(f"f(x) is not defined at the starting guess x₀ = {fmt(x0)}. Choose another start.")
            st.stop()

        # run the selected methods
        runs = []
        if "Newton-Raphson" in which:
            r, xs_, code, msg = newton(fm, f1m, f2m, x0, tol, max_iter)
            runs.append(dict(name="Newton-Raphson", rows=r, xstar=xs_, code=code, msg=msg))
        if "Fixed-point" in which:
            r, xs_, code, msg = fixed_point(fm, f1m, f2m, x0, tol, max_iter, alpha, maximize)
            runs.append(dict(name="Fixed-point", rows=r, xstar=xs_, code=code, msg=msg))
        # reference scan, report and Excel workbook
        landmarks = find_stationary(f1_np, f1m, f2m, fm, a, b)
        ctx = dict(f_expr=f_expr, a=a, b=b, x0=x0, alpha=alpha, tol=tol, max_iter=max_iter, goal=goal, xname=xname, yname=yname,
                   runs=runs, landmarks=landmarks, fm=fm, f2m=f2m)
        title, bottom, sections = build_report(ctx)
        try:
            xlsx_bytes = build_xlsx(ctx, title, bottom, sections)
        except ImportError:  # openpyxl missing: keep the app working without Excel export
            xlsx_bytes = None

        st.markdown('<div class="stephead"><span class="stepno">4</span>Read the results</div>', unsafe_allow_html=True)
        if guide:
            st.markdown('<div class="tip">Stars are the methods\' answers. Triangles mark every valley (▼) and hilltop (▲) found by an '
                        'independent scan, so you can see whether the methods reached the one you wanted.</div>', unsafe_allow_html=True)

        # result cards
        both_ok = len(runs) == 2 and all(r["code"] == "converged" for r in runs)
        winner = None
        if both_ok and len(runs[0]["rows"]) != len(runs[1]["rows"]):
            winner = min(runs, key=lambda r: len(r["rows"]))["name"]
        cols = st.columns(len(runs))
        for col, r in zip(cols, runs):
            kind = kind_of(f2m(r["xstar"]))
            cls = "newton" if r["name"] == "Newton-Raphson" else "fixed"
            status_cls = "c-ok" if r["code"] == "converged" else "c-bad"
            status_txt = {"converged": "Converged", "maxiter": "Out of steps", "diverged": "Diverged", "failed": "Stopped"}[r["code"]]
            win = '<span class="chip2 c-win">Fewest iterations</span>' if winner == r["name"] else ""
            with col:
                st.markdown(
                    f"""<div class="card {cls}"><h4>{r['name']}</h4>
<span class="chip2 {status_cls}">{status_txt}</span><span class="chip2 {KIND_CHIP[kind]}">{KIND_TXT[kind]}</span>{win}
<table style="width:100%;margin-top:10px"><tr>
<td><div class="lbl">Iterations</div><div class="big">{len(r['rows'])}</div></td>
<td><div class="lbl">Answer x*</div><div class="big">{fmt(r['xstar'], 7)}</div></td>
<td><div class="lbl">f(x*)</div><div class="big">{fmt(fm(r['xstar']), 7)}</div></td></tr></table>
<div style="margin-top:8px;font-size:.88rem;color:#4A5568">{html_lib.escape(r['msg'])}</div></div>""", unsafe_allow_html=True)
                want = "min" if not maximize else "max"
                if r["code"] == "converged" and kind in ("min", "max") and kind != want:
                    st.markdown(f'<div class="warn">Caution: You asked for a <b>{goal_word}</b> but this method settled on a '
                                f'<b>{KIND_TXT[kind]}</b>. Try another starting guess (see the triangles on the graph).</div>',
                                unsafe_allow_html=True)
        st.plotly_chart(main_figure(f_np, a, b, runs, landmarks, xname, yname), width="stretch")
        if xlsx_bytes is not None:
            st.download_button("Download iterations as Excel (.xlsx)", xlsx_bytes, "optimum_finder_iterations.xlsx", XLSX_MIME,
                               key="xlsx_setup")
        else:
            st.info("Excel export needs one more package. Run:  python -m pip install openpyxl  then restart the app.")
        with st.expander("Iteration tables (same as your Excel sheet)"):
            tabs_t = st.tabs([r["name"] for r in runs])
            for tt, r in zip(tabs_t, runs):
                with tt:
                    st.dataframe(to_df(r["rows"]), width="stretch", hide_index=True)
        st.markdown('<div class="good">Next: open <b>Watch it think</b> to see each step play out, <b>Compare</b> to see which '
                    'method wins and why, and <b>Summary report</b> for a plain-language write-up.</div>', unsafe_allow_html=True)

    # Learn tab: slope explorer (needs the parsed function)
    with explorer_slot:
        st.markdown("### Try it: feel the slope")
        st.markdown("Drag the slider to walk along **your** current function. Notice the slope (the gold line) flattens out at "
                    "every valley and hilltop. That flat spot is exactly what both methods are looking for.")
        xe = st.slider("Position x", float(a), float(b), float(min(max(x0, a), b)), step=float((b - a) / 300), key="explore_x")
        fe, d1e, d2e = fm(xe), f1m(xe), f2m(xe)
        xs_e = np.linspace(a, b, 600)
        ys_e = f_np(xs_e)
        scale = np.nanpercentile(np.abs(f1_np(xs_e)), 90) if np.isfinite(f1_np(xs_e)).any() else 1.0
        fig_e = go.Figure()
        fig_e.add_trace(go.Scatter(x=xs_e, y=ys_e, mode="lines", name="f(x)", line=dict(color=NAVY, width=3)))
        add_landmarks(fig_e, landmarks)
        if math.isfinite(fe) and math.isfinite(d1e):
            tt_ = np.linspace(xe - (b - a) * 0.15, xe + (b - a) * 0.15, 50)
            fig_e.add_trace(go.Scatter(x=tt_, y=fe + d1e * (tt_ - xe), mode="lines", name="tangent", line=dict(color=GOLD, width=4)))
            fig_e.add_trace(go.Scatter(x=[xe], y=[fe], mode="markers", name="you",
                                       marker=dict(size=16, color=NEWTON_C, line=dict(color=NAVY, width=2))))
        yw_e = y_window(ys_e)
        if yw_e:
            fig_e.update_yaxes(range=yw_e)
        fig_e.update_xaxes(range=[a, b])
        st.plotly_chart(style(fig_e, xname, yname, 360), width="stretch")
        if math.isfinite(d1e):
            if abs(d1e) < 0.03 * (scale or 1):
                st.markdown(f'<div class="good">Slope ≈ <b>{fmt(d1e, 3)}</b>: the ground is flat here, so this is a candidate optimum '
                            f'({KIND_TXT[kind_of(d2e)]}).</div>', unsafe_allow_html=True)
            else:
                down_dir, up_dir = ("right", "left") if d1e < 0 else ("left", "right")
                st.markdown(f'<div class="analogy">Slope = <b>{fmt(d1e, 4)}</b>: the ground tilts <b>{"down" if d1e < 0 else "up"} to the right</b>. '
                            f'Walk <b>{down_dir}</b> to go downhill (towards a valley) or <b>{up_dir}</b> to go uphill (towards a hilltop). '
                            f'Curvature = {fmt(d2e, 3)} ({"bowl" if d2e > 0 else "hill"}-shaped here).</div>', unsafe_allow_html=True)

    # Tab: Watch it think (step through one method)
    with tab_watch:
        st.markdown("### Watch each method think, one step at a time")
        if guide:
            st.markdown('<div class="tip">Pick a method, then drag the slider (or press ▶ Play). The <b>solid dot</b> is where the walker '
                        'stands, the <b>gold line</b> is the slope under its feet, the <b>hollow dot and arrow</b> show where it goes next. '
                        'For Newton, the <b>dashed parabola</b> is the bowl-shaped model it jumps to the bottom of.</div>', unsafe_allow_html=True)
        wm = st.radio("Method", [r["name"] for r in runs], horizontal=True, key="watch_method")
        run = next(r for r in runs if r["name"] == wm)
        rows = run["rows"]
        if not rows:
            st.warning("This method could not take a single step from this starting point.")
        else:
            fig_slot, txt_slot, met_slot = st.empty(), st.empty(), st.empty()
            ctrl1, ctrl2 = st.columns([5, 1])
            with ctrl2:
                play = st.button("▶ Play", width="stretch")
            with ctrl1:
                k = st.slider("Iteration", 0, len(rows) - 1, 0, key="watch_k") if len(rows) > 1 else 0


            # render iteration kk: chart, explanation, numbers
            def show(kk):
                fig_slot.plotly_chart(step_figure(f_np, a, b, run, kk, landmarks, xname, yname, alpha, maximize), width="stretch")
                txt_slot.markdown(f'<div class="analogy">{explain_step(run, kk, alpha, maximize, goal_word, xname)}</div>',
                                  unsafe_allow_html=True)
                rr = rows[kk]
                with met_slot.container():
                    mc = st.columns(5)
                    for c_, lab, val in zip(mc, ["Iteration", f"Position {xname}", "Height f(x)", "Slope f′(x)", "Next position"],
                                            [rr[0], fmt(rr[1], 7), fmt(rr[2], 7), fmt(rr[3], 5), fmt(rr[5], 7)]):
                        c_.markdown(f'<div class="card"><div class="lbl">{lab}</div><div style="font-size:1.15rem;font-weight:700">{val}</div></div>',
                                    unsafe_allow_html=True)


            # Play: up to 40 iterations with a pause
            if play:
                for kk in range(min(len(rows), 40)):
                    show(kk)
                    time.sleep(0.8)
            else:
                show(k)
            if len(rows) >= max_iter:
                st.caption(f"Showing the first {len(rows)} iterations.")

    # Tab: Compare methods
    with tab_compare:
        st.markdown("### Compare the methods")
        if len(runs) == 2:
            n1, n2 = len(runs[0]["rows"]), len(runs[1]["rows"])
            bar = go.Figure(go.Bar(x=[r["name"] for r in runs], y=[len(r["rows"]) for r in runs],
                                   marker_color=[COLORS[r["name"]] for r in runs], text=[len(r["rows"]) for r in runs], textposition="outside"))
            bar.update_yaxes(title="iterations used", rangemode="tozero")
            cb1, cb2 = st.columns([1, 2])
            with cb1:
                st.plotly_chart(style(bar, "", "iterations used", 380), width="stretch")
            with cb2:
                st.plotly_chart(convergence_figure(runs), width="stretch")
            if guide:
                st.markdown('<div class="tip"><b>Reading the right-hand chart:</b> each dot is the size of a step. A line that plunges '
                            'steeply (Newton) is <i>quadratic</i> convergence; a gentle, straight-ish slope (fixed-point) is <i>linear</i> '
                            'convergence. Lower means closer to the answer.</div>', unsafe_allow_html=True)
        else:
            st.plotly_chart(convergence_figure(runs), width="stretch")

        fp_run = next((r for r in runs if r["name"] == "Fixed-point"), None)
        if fp_run is not None and fp_run["rows"]:
            st.markdown("#### Cobweb diagram: the fixed-point walk")
            if guide:
                st.markdown('<div class="analogy">Start on the diagonal at x₀, go <b>up/down</b> to the curve g(x) (that gives the next x), '
                            'then go <b>sideways</b> to the diagonal again. A web that spirals <b>inward</b> converges; one that spirals '
                            '<b>outward</b> diverges. The answer is where g(x) crosses the diagonal.</div>', unsafe_allow_html=True)
            st.plotly_chart(cobweb_figure(f1m, a, b, x0, alpha, maximize, fp_run["rows"], xname), width="stretch")

        # iteration cap for the experiments
        cap = min(max_iter, 200)
        st.markdown("#### Experiment A: how much does the stride α matter?")
        ref = next((r["xstar"] for r in runs if r["code"] == "converged"), None)
        d2_ref = f2m(ref) if ref is not None else float("nan")
        if ref is not None and math.isfinite(d2_ref) and abs(d2_ref) > 1e-9:
            if guide:
                st.markdown('<div class="analogy">We re-ran fixed-point with many different strides. Too small and it crawls; around the sweet '
                            'spot it is fastest; past the stability limit it overshoots and never settles. Newton (dashed line) picks its '
                            'own stride automatically.</div>', unsafe_allow_html=True)
            # Experiment A: fixed-point iterations vs alpha (best 1/|f''|, stability limit 2/|f''|)
            a_opt = 1.0 / abs(d2_ref)
            grid = np.linspace(0.08 * a_opt, 2.7 * a_opt, 46)
            its, okk = [], []
            for al in grid:
                rr_, _, cd, _ = fixed_point(fm, f1m, f2m, x0, tol, cap, float(al), maximize)
                its.append(len(rr_))
                okk.append(cd == "converged")
            sw = go.Figure()
            sw.add_trace(go.Scatter(x=[g for g, o in zip(grid, okk) if o], y=[i for i, o in zip(its, okk) if o], mode="lines+markers",
                                    name="converged", line=dict(color=FIXED_C, width=3)))
            sw.add_trace(go.Scatter(x=[g for g, o in zip(grid, okk) if not o], y=[i for i, o in zip(its, okk) if not o], mode="markers",
                                    name="did not converge", marker=dict(symbol="x", size=9, color=NEWTON_C)))
            sw.add_vline(x=a_opt, line=dict(color=GREEN, dash="dot"), annotation_text="sweet spot 1/|f″|", annotation_position="top")
            sw.add_vline(x=2 * a_opt, line=dict(color=NEWTON_C, dash="dot"), annotation_text="stability limit 2/|f″|", annotation_position="top")
            sw.add_vline(x=alpha, line=dict(color=GOLD, width=3), annotation_text="your α", annotation_position="bottom")
            nrun = next((r for r in runs if r["name"] == "Newton-Raphson" and r["code"] == "converged"), None)
            if nrun:
                sw.add_hline(y=len(nrun["rows"]), line=dict(color=NEWTON_C, dash="dash"), annotation_text="Newton")
            st.plotly_chart(style(sw, "stride α", f"iterations needed (capped at {cap})", 400), width="stretch")
        else:
            st.info("This experiment needs a converged answer with non-zero curvature. Adjust the settings so one method converges.")

        st.markdown("#### Experiment B: does the starting point matter?")
        if guide:
            st.markdown('<div class="analogy">We started each method from 61 different places across your window and plotted where it ended up. '
                        'A flat line means "always reaches the same answer". Steps mean different starts reach different valleys/hilltops. '
                        'Crosses mark starts that failed to converge.</div>', unsafe_allow_html=True)
        # Experiment B: final x* from 61 starting points
        starts = np.linspace(a, b, 61)
        sb = go.Figure()
        for lm in landmarks:
            nm, col, _ = LANDMARK_STYLE[lm["kind"]]
            sb.add_hline(y=lm["x"], line=dict(color=col, dash="dot", width=1.5), annotation_text=nm.split(" (")[0],
                         annotation_position="right")
        for name in [r["name"] for r in runs]:
            okx, oky, bx, by = [], [], [], []
            for s in starts:
                if not math.isfinite(fm(float(s))):
                    continue
                if name == "Newton-Raphson":
                    _, xf, cd, _ = newton(fm, f1m, f2m, float(s), tol, cap)
                else:
                    _, xf, cd, _ = fixed_point(fm, f1m, f2m, float(s), tol, cap, alpha, maximize)
                if cd == "converged" and a - (b - a) <= xf <= b + (b - a):
                    okx.append(s); oky.append(xf)
                else:
                    bx.append(s); by.append(xf if math.isfinite(xf) and abs(xf) < 1e6 else np.nan)
            off = 0.004 * (b - a) * (1 if name == "Newton-Raphson" else -1)
            sb.add_trace(go.Scatter(x=okx, y=[v + off for v in oky], mode="markers", name=name,
                                    marker=dict(size=9, color=COLORS[name], line=dict(color="white", width=1))))
            if bx:
                sb.add_trace(go.Scatter(x=bx, y=by, mode="markers", name=f"{name} (failed)", marker=dict(symbol="x", size=8, color=COLORS[name])))
        sb.update_xaxes(range=[a, b])
        sb.update_yaxes(range=[a - 0.05 * (b - a), b + 0.05 * (b - a)])
        st.plotly_chart(style(sb, f"starting guess x₀ ({xname})", "where it ended up (x*)", 420), width="stretch")

    # Tab: Summary report and downloads
    with tab_report:
        st.markdown("### Summary report")
        st.markdown(f'<div class="card gold"><div class="lbl">Bottom line</div><div style="font-size:1.12rem;font-weight:600;margin-top:4px">'
                    f'{md_inline_to_html(bottom)}</div></div>', unsafe_allow_html=True)
        for head, items in sections:
            with st.expander(head, expanded=head[0] in "357"):
                for it in items:
                    st.markdown(f"- {it}")
        md_text = report_to_markdown(title, bottom, sections)
        html_text = report_to_html(title, bottom, sections)
        # both methods' iterations in one table (CSV)
        all_df = pd.concat([to_df(r["rows"]).assign(method=r["name"]) for r in runs], ignore_index=True)
        d1_, d2_, d3_, d4_ = st.columns(4)
        d1_.download_button("Report (HTML, printable)", html_text, "optimum_finder_report.html", "text/html", width="stretch")
        d2_.download_button("Report (Markdown)", md_text, "optimum_finder_report.md", "text/markdown", width="stretch")
        if xlsx_bytes is not None:
            d3_.download_button("Iterations (Excel .xlsx)", xlsx_bytes, "optimum_finder_iterations.xlsx", XLSX_MIME, width="stretch")
        else:
            d3_.caption("Excel export: python -m pip install openpyxl")
        d4_.download_button("Iterations (CSV)", all_df.to_csv(index=False), "iterations.csv", "text/csv", width="stretch")

    render_footer()


# ---- Appearance --------------------------------------------------------------
NAVY, NEWTON_C, FIXED_C, GOLD = "#0B2B22", "#D9622B", "#0B6B50", "#E0A526"
GREEN, PURPLE, GREY = "#0B6B50", "#6B5B95", "#7C8C85"
COLORS = {"Newton-Raphson": NEWTON_C, "Fixed-point": FIXED_C}
KIND_CHIP = {"min": "c-min", "max": "c-max", "flat": "c-flat", "unknown": "c-flat"}
LANDMARK_STYLE = {"min": ("Valley (local min)", GREEN, "triangle-down"),
                  "max": ("Hill top (local max)", PURPLE, "triangle-up"),
                  "flat": ("Flat spot", GREY, "diamond"), "unknown": ("Flat spot", GREY, "diamond")}

CSS = """
<style>
:root {--ink:#0B2B22; --muted:#53655E; --line:#D5E5DD; --bg:#F1F8F5; --green:#0B4F3A; --green2:#0B6B50;
       --peach:#FBE3D2; --mint:#CDEBDD; --orange:#D9622B; --gold:#E0A526;}
.stApp {background: var(--bg); color: var(--ink);}
header[data-testid="stHeader"] {background: transparent;}
#MainMenu, .stDeployButton, footer {visibility: hidden;}
.block-container {padding-top: 0.6rem; max-width: 1120px;}
html, body, [class*="css"], .stMarkdown, label, p, li, td, th {color: var(--ink);}
h1, h2, h3, h4 {color: var(--ink); letter-spacing: -0.01em;}
h3 {font-size: 1.45rem !important; margin-top: 1.4rem !important; padding-bottom: .2rem;}
h4 {font-size: 1.1rem !important;}
/* top bar + title block */
.topbar {display:flex; align-items:center; justify-content:space-between; padding: 10px 0 14px 0; border-bottom:1px solid var(--line);}
.brand {display:flex; align-items:center; gap:12px;}
.logo {width:40px; height:40px; background:var(--green); border-radius:10px; display:flex; align-items:center; justify-content:center;}
.brand b {display:block; font-size:.98rem; line-height:1.15;} .brand span {font-size:.8rem; color:var(--muted);}
.status {font-size:.85rem; color:var(--muted);} .status i {display:inline-block; width:8px; height:8px; border-radius:50%;
        background:var(--green2); margin-right:7px;}
.eyebrow {margin-top:34px; font-size:.78rem; letter-spacing:.08em; text-transform:uppercase; color:var(--muted); font-weight:600;}
.eyebrow em {color:var(--gold); font-style:normal; margin-right:6px;}
.ttl {font-family:"Iowan Old Style","Palatino Linotype",Palatino,"Book Antiqua",Georgia,serif; font-size:3.4rem;
      font-weight:400; line-height:1.05; margin:10px 0 12px 0; color:var(--ink);}
.sub {font-size:1.08rem; color:var(--muted); max-width:640px; line-height:1.5;}
.sub b {color:var(--ink);}
.pill {display:inline-flex; align-items:center; gap:8px; background:#fff; border:1px solid var(--line); border-radius:8px;
       padding:8px 14px; font-size:.85rem; color:var(--muted);}
.guide-h {margin:30px 0 14px 0; font-size:.78rem; letter-spacing:.08em; text-transform:uppercase; color:var(--muted); font-weight:600;}
.gstep {display:flex; gap:14px; align-items:flex-start; margin-bottom:6px;}
.gnum {flex:0 0 30px; height:30px; border-radius:50%; display:flex; align-items:center; justify-content:center; font-weight:700; font-size:.9rem;}
.g1 {background:var(--green); color:#fff;} .g2 {background:var(--peach); color:#8A4B1E;} .g3 {background:var(--mint); color:var(--green);}
.gstep b {display:block; font-size:.98rem;} .gstep span {font-size:.82rem; color:var(--muted);}
.rule {border:0; border-top:1px solid var(--line); margin: 22px 0 6px 0;}
/* cards */
.card {background:#fff; color:var(--ink); border-radius:12px; padding:16px 18px; border:1px solid var(--line);
       height:100%; margin-bottom:8px;}
.card h4 {margin:0 0 6px 0; color:var(--ink); font-size:1.05rem;}
.card.newton {border-top:4px solid var(--orange);} .card.fixed {border-top:4px solid var(--green2);}
.card.gold {border-top:4px solid var(--gold);}
.card .big {font-size:1.7rem; font-weight:700; line-height:1.15;}
.card .lbl {font-size:.72rem; text-transform:uppercase; letter-spacing:.07em; color:var(--muted); font-weight:600;}
/* section headers inside tabs */
.stephead {display:flex; align-items:center; margin: 30px 0 10px 0; padding-top:18px; border-top:1px solid var(--line);
           font-size:1.25rem; font-weight:700;}
.stepno {display:inline-flex; align-items:center; justify-content:center; background:var(--green); color:#fff;
         border-radius:50%; width:28px; height:28px; font-weight:700; font-size:.85rem; margin-right:12px;}
/* notes */
.tip, .analogy, .warn, .good {padding:11px 15px; border-radius:10px; margin:8px 0; color:var(--ink); font-size:.93rem; line-height:1.5;}
.tip {background:#fff; border:1px solid var(--line); border-left:4px solid var(--gold);}
.analogy {background:#E6F3EC; border:1px solid #CFE6DA; border-left:4px solid var(--green2);}
.warn {background:#FCEFE6; border:1px solid #F4D7C3; border-left:4px solid var(--orange);}
.good {background:#E3F4EA; border:1px solid #C9E7D6; border-left:4px solid var(--green);}
.chip2 {display:inline-block; border-radius:999px; padding:2px 10px; font-size:.76rem; font-weight:600; margin-right:6px;}
.c-min {background:#DAF0E5; color:#0B5A40;} .c-max {background:#ECE7F5; color:#4F4180;}
.c-flat {background:#ECF1EE; color:#4A5A54;} .c-ok {background:#DAF0E5; color:#0B5A40;}
.c-bad {background:#FBE3D6; color:#9B3C12;} .c-win {background:#FBEFC8; color:#7A5A00;}
.eq {font-family: ui-monospace, Menlo, Consolas, monospace; background:#EAF3EE; color:var(--ink);
     padding:1px 6px; border-radius:5px; font-size:.9rem;}
/* widgets */
.stTabs [data-baseweb="tab-list"] {gap: 6px; border-bottom: 1px solid var(--line);}
.stTabs [data-baseweb="tab"] {height: 44px; padding: 0 14px; color: var(--muted); font-weight:600;}
.stTabs [aria-selected="true"] {color: var(--green) !important;}
.stTabs [data-baseweb="tab-highlight"] {background: var(--green) !important;}
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="base-input"] {background:#fff !important; border-radius:8px !important;}
[data-baseweb="input"] input {color: var(--ink) !important;}
div[data-testid="stPlotlyChart"], div[data-testid="stDataFrame"] {background:#fff; border:1px solid var(--line); border-radius:12px; padding:6px;}
.stDownloadButton button, .stButton button {background:var(--green); color:#fff; border:0; border-radius:8px; font-weight:600;}
.stDownloadButton button:hover, .stButton button:hover {background:var(--green2); color:#fff;}
.stDownloadButton button p, .stButton button p {color:#fff;}
details {background:#fff; border:1px solid var(--line) !important; border-radius:10px !important;}
[data-testid="stSegmentedControl"] button[aria-checked="true"], [data-testid="stSegmentedControl"] button[aria-pressed="true"] {background: var(--green) !important; color:#fff !important;}
</style>
"""


def style(fig, xt, yt, h=430):
    fig.update_layout(
        template="plotly_white", height=h, margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", y=1.13, x=0), font=dict(color=NAVY, size=13, family="Inter, Segoe UI, Helvetica, Arial, sans-serif"),
        paper_bgcolor="white", plot_bgcolor="white", xaxis_title=xt, yaxis_title=yt, hovermode="closest",
    )
    fig.update_xaxes(gridcolor="#E3EDE7", zerolinecolor="#C9D9D0")
    fig.update_yaxes(gridcolor="#E3EDE7", zerolinecolor="#C9D9D0")
    return fig


def apply_styling():
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
    """<div class="topbar"><div class="brand"><div class="logo">
<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12h4l3-8 4 16 3-8h4"/></svg></div>
<div><b>Optimum Finder</b><span>Numerical optimization workspace</span></div></div>
<div class="status"><i></i>1 variable · 2 methods</div></div>
<div style="display:flex;justify-content:space-between;align-items:flex-end;gap:24px">
<div><div class="eyebrow"><em>✦</em>Numerical methods · Interactive lab</div>
<div class="ttl">Optimum Finder</div>
<div class="sub">Find where <b>f′(x) = 0</b>, then compare how Newton–Raphson and fixed-point iteration reach the answer.</div></div>
<div class="pill">◎ &nbsp;Minimum or maximum</div></div>
<div class="guide-h">Your three-step guide</div>
<div class="gstep"><div class="gnum g1">1</div><div><b>Define your function</b><span>Start with an example or enter f(x).</span></div></div>
<div class="gstep"><div class="gnum g2">2</div><div><b>Choose a goal and start</b><span>Set a minimum or maximum and an initial x₀.</span></div></div>
<div class="gstep"><div class="gnum g3">3</div><div><b>Compare the steps</b><span>Read the charts, status, iteration table and report.</span></div></div>
<hr class="rule">""",
    unsafe_allow_html=True)


def render_footer():
    st.markdown("<div style='text-align:center;color:#8A94A6;margin:26px 0 6px 0;font-size:.85rem'>Built with Streamlit · SymPy · Plotly</div>",
                unsafe_allow_html=True)


main()