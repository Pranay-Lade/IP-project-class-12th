
import io

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sympy as sp
import streamlit as st

st.set_page_config(page_title="Graph Calculator", layout="wide")

# ---- Helper functions ----
def safe_sympify(expr_str: str):
    """Convert a user expression string to a sympy expression safely.
    We allow common math functions via sympy's namespace.
    Raises: SympifyError on failure.
    """
    # define allowed symbols and functions
    allowed = {k: getattr(sp, k) for k in [
        'sin','cos','tan','asin','acos','atan','sinh','cosh','tanh',
        'exp','log','sqrt','Abs','sign'
    ]}
    x = sp.Symbol('x')
    allowed['x'] = x
    # Also expose pi, E
    allowed['pi'] = sp.pi
    allowed['E'] = sp.E
    # sympify using this small namespace
    return sp.sympify(expr_str, locals=allowed)


def expr_to_callable(sympy_expr):
    """Convert a sympy expression to a numpy-callable function using lambdify."""
    # Use modules 'numpy' for numeric evaluation
    f = sp.lambdify(sp.Symbol('x'), sympy_expr, modules=['numpy', {'Abs': np.abs}])
    return f


def generate_x_values(xmin, xmax, samples):
    return np.linspace(xmin, xmax, samples)


def compute_values(func, xs):
    # wrap to capture runtime errors (like invalid domain)
    try:
        ys = func(xs)
        # convert scalars to arrays
        if np.isscalar(ys):
            ys = np.full_like(xs, ys, dtype=float)
        ys = np.array(ys, dtype=float)
    except Exception:
        # if evaluation fails, return NaNs
        ys = np.full_like(xs, np.nan, dtype=float)
    return ys

# ---- UI ----
st.title("📈 Simple Graph Calculator")
st.markdown(
    "Enter one or more expressions in the variable `x` (one per line). Examples: `sin(x)`, `x**2 + 3*x - 5`, `exp(-x**2)`"
)

with st.sidebar:
    st.header("Controls")
    expr_input = st.text_area("Expressions (one per line)", value="sin(x)\ncos(x)")
    xmin = st.number_input("x min", value=-10.0, format="%f")
    xmax = st.number_input("x max", value=10.0, format="%f")
    if xmax <= xmin:
        st.error("x max must be greater than x min.")
    samples = st.slider("Samples (resolution)", min_value=50, max_value=4000, value=500, step=10)
    show_derivative = st.checkbox("Plot derivative(s)")
    show_integral = st.checkbox("Shade definite integral(s)")
    integral_a = st.number_input("Integral a (left)", value=0.0, format="%f")
    integral_b = st.number_input("Integral b (right)", value=1.0, format="%f")
    show_table = st.checkbox("Show values table")
    grid = st.checkbox("Show grid", value=True)
    tight_layout = st.checkbox("Tight layout for PNG export", value=True)
    st.markdown("---")
    st.markdown("**Export**")
    export_png = st.button("Export PNG")
    export_csv = st.button("Download CSV of first expression")

# parse expressions
lines = [line.strip() for line in expr_input.splitlines() if line.strip()]
if len(lines) == 0:
    st.warning("Please enter at least one expression.")
    st.stop()

# prepare x values
xs = generate_x_values(xmin, xmax, samples)

parsed_exprs = []  # list of tuples (original_str, sympy_expr, callable)
errors = []
for line in lines:
    try:
        s = safe_sympify(line)
        f = expr_to_callable(s)
        parsed_exprs.append((line, s, f))
    except Exception as e:
        errors.append((line, str(e)))

if errors:
    st.error("Some expressions failed to parse:")
    for ln, msg in errors:
        st.write(f"- `{ln}` : {msg}")

# Build the plot using matplotlib
fig, ax = plt.subplots(figsize=(8, 5))
for orig, sym_expr, func in parsed_exprs:
    ys = compute_values(func, xs)
    ax.plot(xs, ys, label=orig)
    # derivative
    if show_derivative:
        try:
            deriv = sp.diff(sym_expr, sp.Symbol('x'))
            deriv_f = expr_to_callable(deriv)
            yds = compute_values(deriv_f, xs)
            ax.plot(xs, yds, linestyle='--', label=f"d/dx({orig})")
        except Exception:
            # ignore derivative failures
            pass
    # integral shading
    if show_integral:
        try:
            # numerical integral between integral_a and integral_b using trapz
            mask = (xs >= min(integral_a, integral_b)) & (xs <= max(integral_a, integral_b))
            area_x = xs[mask]
            area_y = compute_values(func, area_x)
            ax.fill_between(area_x, area_y, where=~np.isnan(area_y), alpha=0.2)
            # compute numeric value for display
            integral_val = np.trapz(area_y, area_x)
            ax.annotate(f"∫ {orig} = {integral_val:.4g}", xy=(0.02, 0.95), xycoords='axes fraction')
        except Exception:
            pass

ax.set_xlim(xmin, xmax)
ax.set_xlabel('x')
ax.set_ylabel('f(x)')
ax.legend()
if grid:
    ax.grid(True)

st.pyplot(fig)

# Display table
if show_table and len(parsed_exprs) > 0:
    # produce DataFrame with x and each expression's y values
    table_df = pd.DataFrame({'x': xs})
    for i, (orig, _, func) in enumerate(parsed_exprs):
        table_df[orig] = compute_values(func, xs)
    # show head and allow full display
    st.markdown("### Values")
    st.dataframe(table_df)

# Export PNG
if export_png:
    buf = io.BytesIO()
    if tight_layout:
        fig.tight_layout()
    fig.savefig(buf, format='png')
    buf.seek(0)
    st.download_button("Download plot PNG", data=buf, file_name='plot.png', mime='image/png')

# Export CSV of first expression
if export_csv:
    if len(parsed_exprs) == 0:
        st.error("No valid expressions to export.")
    else:
        _, _, first_f = parsed_exprs[0]
        df = pd.DataFrame({'x': xs, parsed_exprs[0][0]: compute_values(first_f, xs)})
        csv_bytes = df.to_csv(index=False).encode('utf-8')
        st.download_button("Download CSV", data=csv_bytes, file_name='values.csv', mime='text/csv')

# Also show LaTeX of parsed expressions
st.markdown("---")
st.markdown("### Parsed expressions (SymPy)")
for orig, sym_expr, _ in parsed_exprs:
    st.latex(sp.latex(sym_expr))

st.markdown("---")
st.markdown("**Notes & safety**: This app uses SymPy to parse expressions and NumPy for numeric evaluation. Avoid running untrusted code in environments where arbitrary code execution is a concern. The parsing namespace is limited to common math functions.")

# Footer: quick usage tips
st.info("Tip: Use `x**2` for x squared, `exp(x)` for e**x, and `log(x)` for natural log. Use `pi` for π.")
