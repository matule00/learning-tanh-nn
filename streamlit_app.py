"""Run with streamlit run streamlit_app.py. Requires streamlit and mpmath."""
import streamlit as st
from mpmath import mp as _mp

# Avoid changing precision for other Streamlit sessions.
mp = _mp.clone()
mp.dps = 80
log, tanh, sqrt = mp.log, mp.tanh, mp.sqrt


def logcosh(x):
    x = abs(x)
    return x + mp.log1p(mp.exp(-2*x)) - log(2)


def layer_constraints(q, B, c, eps):
    """Return the two real layer thresholds and D(j) = j*A + H."""
    u = 1 / mp.mpf(q)
    t = c / B if q == 1 else c * B**(1-2*u)
    if t <= 1:
        raise ValueError(r"The theorem requires $\tilde c>1$.")
    a = mp.acosh(sqrt(t))
    rho = 1 / (t * sqrt(1 - (2*a/(t+1))**2) + 1)
    # h = log(pi(tilde c))/2, so (pi-1)/(pi+1) = tanh(h).
    h = 2 * (1-rho) * a
    K = 2*logcosh(t*tanh(h)) - log(t)
    A = log(t) - 2*logcosh(2*a*rho)
    if K <= 0 or A <= 0:
        raise ValueError("The layer denominators are not numerically positive.")
    extra = (log(c) + log(t) - log(eps) - 2*logcosh(h)) / K
    k_min = 3 + max(0, int(mp.ceil(extra)))

    b = B**(-u)
    x = b*tanh(c/2)
    y = b*(c-tanh(c/2))
    theta = 9*tanh(x)/(50*mp.cosh(x)**2)
    omega = 3*tanh(y)/(5*y)
    j_req = log(5*B**(3*u)*a*rho/(c**2*tanh(2*x)*tanh(y)**2)) / A
    j_min = max(1, int(mp.ceil(j_req)))
    H = log(theta*c**2*(c-tanh(c/2))**2/(16*B**(5*u)*a*rho))
    return t, theta, omega, 3+extra, k_min, j_req, j_min, A, H


def bound(p, c, t, omega, s, m):
    C = c * sqrt(1-1/t**2) / 4
    if p == mp.inf:
        return C, C
    C *= mp.exp((s*(log(omega/2) - log(s)/2) - 2*log(2))/p)
    return C, C * mp.exp(-log(m)/p)


def tex(v):
    val = mp.nstr(v, 3)
    if 'e' in val:
        base, power = val.split('e')
        return rf"{base}\times 10^{{{int(power)}}}"
    return val


st.set_page_config(layout="wide")

st.title("MC Error Lower Bound for Tanh NNs")
st.caption(
    r"""
    Interactive verification of Monte Carlo lower bounds for $L^p$ approximation
    of classes containing $\tanh$ neural networks.
    """
)

st.info(
    "📄 Paper: "
    "[*Limitations of Learning Tanh Neural Networks with Finite Precision*]"
    "(https://arxiv.org/abs/2606.11104)"
)

# helper for sidebar inputs with optional ∞ / auto locking
def num_input(name, min_val, default, inf_possible=True, max_val=None, step=1, auto_possible=True):
    if name not in st.session_state:
        st.session_state[name] = default
        if inf_possible:
            st.session_state[f"{name}_inf"] = False
        elif auto_possible:
            st.session_state[f"{name}_auto"] = True

    col1, col2 = st.sidebar.columns([3,1.5])

    # formatting rule depending on variable type
    if name == "$\\varepsilon_{p}$" or name == "$m_{\\max}$":
        fmt = "%.2e"
    elif isinstance(step, int):
        fmt = "%d"
    else:
        fmt = "%.2f"

    is_inf = st.session_state.get(f"{name}_inf", False)
    is_auto = st.session_state.get(f"{name}_auto", False)

    # lock value if automatically determined
    if is_auto:
        st.session_state[name] = default

    with col1:
        val = st.number_input(
            name,
            min_value=min_val,
            max_value=max_val,
            step=step,
            key=name,
            disabled=is_inf or is_auto,
            format=fmt
        )

    # right-side toggles (∞ or auto mode)
    with col2:
        if inf_possible:
            st.checkbox("∞", key=f"{name}_inf")
        elif auto_possible:
            st.checkbox("auto", key=f"{name}_auto")

    return mp.inf if (inf_possible and is_inf) else val


# --- UI section ---
st.sidebar.markdown("## Parameters")

# reset all inputs
if st.sidebar.button("Reset parameters", type="primary"):
    st.session_state.clear()
    st.rerun()


# fixed hyperparameters
p = num_input("$p$", 1, 4, auto_possible=False)
q = num_input("$q$", 1, 4, auto_possible=False)
d = num_input("$d$", 1, 15, inf_possible=False, auto_possible=False)
B = num_input("$B$", 1, 45, inf_possible=False, auto_possible=False)
L = num_input("$L$", 7, 12, inf_possible=False, auto_possible=False)
c = num_input("$c$", 0.0, 2.0, step=0.01, inf_possible=False, auto_possible=False)



c = mp.mpf(str(c))
tilde_c = c/B if q == 1 else c * B**(1-2/mp.mpf(q))
st.divider()
st.markdown("### Structural assumptions")
relation = ">" if tilde_c > 1 else r"\le"
width_relation = r"\ge" if B >= 2*d else "<"
st.latex(rf"\tilde c = B^{{1-\frac2q}}c \approx {tex(tilde_c)} {relation} 1,"
         rf"\quad B {width_relation} 2d")
if tilde_c <= 1:
    st.error(r"Violation: $\tilde c \le 1$")
    st.stop()
if B < 2*d:
    st.error(r"Violation: $B < 2d$")
    st.stop()

e_p = num_input(r"$\varepsilon_{p}$", 0.0, 1e-16, step=1e-16,
                inf_possible=False, auto_possible=False)
if e_p <= 0:
    st.error(r"Precision must satisfy $\varepsilon_p > 0$.")
    st.stop()
e_p = mp.mpf(str(e_p))
try:
    _, theta, omega, k_ass, k_min, j_ass, j_min, A, H = layer_constraints(q,B,c,e_p)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

L_min = k_min+j_min+3
if L < L_min:
    st.error(rf"The layer constraints require $L\ge {L_min}$.")
    st.stop()

mode = st.checkbox("Set $j,k$ and $s$ automatically", value=True, key="automatic")
k = k_min
if not mode:
    col1, col2, col3 = st.columns(3)
    k = col1.number_input("$k$", min_value=k_min, max_value=L-3-j_min, value=k_min)
j = L-3-k
if not mode:
    col2.number_input("$j$", min_value=j_min, max_value=L-3-k_min, value=j,
                      disabled=True, key=f"j_{j}", help="Determined by $j = L − 3 − k$.")

m_max = num_input(r"$m_{\max}$", min_val=1e0, default=1e5, step=1e5,
                  inf_possible=False, auto_possible=False)
if not m_max.is_integer():
    st.error(r"$m_{\max}$ must be a positive integer.")
    st.stop()
m_max = mp.mpf(str(m_max))
D = j*A + H
if D <= 0:
    st.error(r"No feasible $s$ exists. The denominator must be positive. "
             r"Increase $L$ or decrease $k$ if possible.")
    st.stop()
s_ass = 2*log(4*m_max)/D
s_min = max(1, int(mp.ceil(s_ass)))
P = (L-2)*B**2 + (L+d)*B + 1
if s_min > d:
    st.error(r"Constraint $s \le d$ cannot be satisfied; adjust parameters, $\varepsilon_p$ or $m_{\max}$.")
else:
    s = s_min if mode else col3.number_input("$s$", min_value=s_min, max_value=d, value=s_min)
    st.divider()
    st.markdown("### Final bound")
    final_const, worst_lower_bound = bound(p,c,tilde_c,omega,s,m_max)
    m_form = r"\cdot m^{-\frac1p}"
    error_formula = r"\operatorname{err}_m^{MC}\!\left(U, L^p([0,1]^d)\right)\;\ge\;"
    lower_bound_formula = r"c\frac{\sqrt{\tilde c^{\,2}-1}}{4\tilde c}\cdot\left(\frac{\Omega}{2^{1+\frac{2}{s}}\sqrt{s}}\right)^{\frac{s}{p}}m^{-\frac{1}{p}}"
    scientific = mp.nstr(final_const, 3, min_fixed=0, max_fixed=0, strip_zeros=False)
    mantissa, _, power = scientific.partition("e")
    exp = int(power or 0)
    st.markdown(
        r"Every algorithm with precision $\varepsilon_p$ using $m \leq m_{\max}$ samples "
        r"on average to approximate the class of neural networks with input dimension $d$, width $B$, "
        r"depth $L$, and $\ell^q$-bounded weights by $c$ incurs a worst-case expected $L^p$ error of at least:"
    )
    st.latex(rf"{error_formula}{lower_bound_formula} \approx {mantissa} \cdot 10^{{{exp}}} {m_form}")
    if worst_lower_bound < e_p:
        scope = "every" if final_const < e_p else "some"
        st.warning(rf"The bound is below $\varepsilon_p$ for {scope} $m$ and remains valid.")

# optional showing the expressions
with st.expander("Show computation parameters"):
    k_assump_formula = r"3 + \frac{\ln\!\left( \frac{4c \tilde c}{\varepsilon_p \pi(\tilde c)\left(1+\pi(\tilde c)^{-1}\right)^2} \right)}{\ln \!\left( \frac{\cosh^2\!\left(\tilde c\frac{\pi(\tilde c)-1}{\pi(\tilde c)+1}\right)}{\tilde c} \right)} \le k"

    st.markdown("#### Layer allocation")
    st.write("Assumption on $3\\le k \\in \\mathbb N$:")
    st.latex(rf"{tex(k_ass)} \approx {k_assump_formula} \, .")

    st.write("Assumptions on $j \\in \\mathbb N$:")

    j_assump_formula = r"\frac{\ln\left( \frac{5 B^{\frac3q}\operatorname{arccosh}\left(\sqrt{\tilde c}\right)\,\rho(\tilde c)}{c^2\tanh(2B^{-1/q}\tanh(\frac c2))\tanh^2\left[B^{-1/q}(c - \tanh(\frac c2))\right]} \right)}{\ln\left(  \frac{\tilde c}{\cosh^2\left[2\operatorname{arccosh}(\sqrt{\tilde c})\rho(\tilde c)\right]} \right)} \leq j"
    st.latex(rf"{tex(j_ass)} \approx {j_assump_formula} \, .")
    st.write("Hence:")

    L_formula = r"L = 3 + k + j"
    st.latex(rf"{L_formula} \ge {L_min} \, .")

    st.markdown("#### Dimension constraint")
    st.write("Assumption on $s \\in \\mathbb N$:")

    s_formula = r"d \;\ge\; s \;\ge\;\frac{2\ln(4m_{\max})}{j\,\ln\!\Big( \frac{\tilde c}{\cosh^2\!\left[2\operatorname{arccosh}(\sqrt{\tilde c})\,\rho(\tilde c)\right]} \Big)+\ln\!\left(\frac{ \Theta\,c^2(c-\tanh(c/2))^2}{16\,B^{5/q}\operatorname{arccosh}(\sqrt{\tilde c})\,\rho(\tilde c)}\right)}"
    st.latex(rf"{s_formula} \approx {tex(s_ass)} \, .")

    st.markdown("##### Total number of weight parameters:")
    st.latex(rf"P = B^2(L-2) + B(L+d) + 1 = {P}")
