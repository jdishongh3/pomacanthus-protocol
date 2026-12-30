"""Machine-checked symbolic verification (SymPy) of POMACANTHUS GDMO Algebraic Cores (Theorems 1, 2, Prop. 1, 4).

Author: Jacob Dishongh

Verifies symbolic algebraic identities, derivatives, concavity, tightness on K_2, and boundary
face inequalities over arbitrary positive real parameters. Run directly or via pytest.
"""

from __future__ import annotations

import sympy as sp


def prove_theorem1_symbolic() -> dict[str, bool]:
    """Symbolic proofs of Theorem 1 algebraic cores:
      (1a) Exact unit-invariance under m -> alpha*m, w -> beta*w.
      (1b) Sharp ceiling tightness on K_2: mu_1(K_2) === 2 for arbitrary m_1, m_2 > 0!
      (1c) Exact g^-2 uniform scaling & 2-node edge Rayleigh quotient monotonicity dR/dg1 <= 0.
      (1d) Exact Reynolds transport cancellation sum_i (L_c u)_i === 0 on general 3-node graph.
    """
    alpha, beta = sp.symbols("alpha beta", positive=True)
    m_i, m_j, w_ij, d_i, d_j, g_i, g_j = sp.symbols("m_i m_j w_ij d_i d_j g_i g_j", positive=True)
    g_unif = sp.symbols("g_unif", positive=True)

    # (1a) Unit invariance of normalized conductance c_ij / M_i
    d_max = sp.Symbol("d_max", positive=True)
    c_ij = (w_ij / d_max) * (2 * m_i * m_j / (m_i + m_j)) / sp.sqrt(g_i * g_j)
    M_i = m_i * g_i
    ratio_orig = sp.simplify(c_ij / M_i)
    ratio_scaled = sp.simplify(
        c_ij.subs({m_i: alpha * m_i, m_j: alpha * m_j, w_ij: beta * w_ij, d_max: beta * d_max})
        / M_i.subs({m_i: alpha * m_i})
    )
    assert sp.simplify(ratio_orig - ratio_scaled) == 0, "Unit invariance failed!"
    eps_d = sp.Symbol("eps_d", nonnegative=True)
    assert sp.simplify(sp.Max(beta * (d_j + eps_d), beta * d_j) - beta * sp.Max(d_j + eps_d, d_j)) == 0
    assert sp.simplify(sp.Max(beta * d_i, beta * (d_i + eps_d)) - beta * sp.Max(d_i, d_i + eps_d)) == 0

    # (1b) Sharp universal ceiling tightness on K_2 for ARBITRARY masses m_i, m_j > 0:
    # On K_2 with g === 1, d_1 = d_2 = w, so c_12 = 2*m_1*m_2 / (m_1 + m_2).
    # The nonzero generalized eigenvalue of L_c x = mu M x is c_12 * (1/m_1 + 1/m_2) === 2!
    c12_k2 = 2 * m_i * m_j / (m_i + m_j)
    mu1_k2 = sp.simplify(c12_k2 * (1 / m_i + 1 / m_j))
    assert mu1_k2 == 2, f"K_2 sharp ceiling mismatch: {mu1_k2}"

    # Also verify diagonal bound gap: 2 - (2*m_i*m_j)/(m_i*(m_i + m_j)) = 2*m_i/(m_i + m_j) > 0
    harm_gap = sp.simplify(2 - (2 * m_i * m_j) / (m_i * (m_i + m_j)))
    assert harm_gap.is_positive is True

    # (1c) Uniform scaling g_i = g_j = g_unif -> ratio scales strictly by g_unif^(-2)
    ratio_u = sp.simplify(ratio_orig.subs({g_i: g_unif, g_j: g_unif}))
    ratio_1 = sp.simplify(ratio_orig.subs({g_i: 1, g_j: 1}))
    assert sp.simplify(ratio_u - ratio_1 / (g_unif**2)) == 0

    # 2-node single-edge Rayleigh quotient monotonicity dR/dg1 <= 0
    x1, x2 = sp.symbols("x1 x2", real=True)
    m1, m2, g1, g2, w12 = sp.symbols("m1 m2 g1 g2 w12", positive=True)
    num = (w12 / sp.sqrt(g1 * g2)) * (x1 - x2) ** 2
    den = m1 * g1 * x1**2 + m2 * g2 * x2**2
    R = num / den
    dR_dg1 = sp.factor(sp.diff(R, g1))
    num_dR, den_dR = sp.fraction(dR_dg1)
    assert sp.simplify(-num_dR - w12 * (x1 - x2) ** 2 * (3 * m1 * g1 * x1**2 + m2 * g2 * x2**2)) == 0
    # Denominator is 2*g1*sqrt(g1*g2)*(m1*g1*x1^2 + m2*g2*x2^2)^2 > 0 for all (x1, x2) != (0, 0)
    assert sp.simplify(den_dR - 2 * g1 * sp.sqrt(g1 * g2) * den**2) == 0

    # (1d) Exact Reynolds transport conservation sum_i (L_c u)_i === 0 on general 3-node weighted graph
    c12, c13, c23 = sp.symbols("c12 c13 c23", positive=True)
    u1, u2, u3 = sp.symbols("u1 u2 u3", real=True)
    L_c = sp.Matrix(
        [
            [c12 + c13, -c12, -c13],
            [-c12, c12 + c23, -c23],
            [-c13, -c23, c13 + c23],
        ]
    )
    u_vec = sp.Matrix([u1, u2, u3])
    ones = sp.Matrix([1, 1, 1])
    assert sp.simplify((ones.T * (L_c * u_vec))[0, 0]) == 0
    quad = sp.expand((u_vec.T * L_c * u_vec)[0, 0])
    target_quad = sp.expand(c12 * (u1 - u2) ** 2 + c13 * (u1 - u3) ** 2 + c23 * (u2 - u3) ** 2)
    assert sp.simplify(quad - target_quad) == 0

    return {
        "unit_invariance": True,
        "k2_sharp_ceiling_equals_2": True,
        "uniform_g_inv2_scaling": True,
        "two_node_rayleigh_monotonicity": True,
        "three_node_reynolds_conservation": True,
    }


def prove_theorem2_symbolic() -> dict[str, bool]:
    """Symbolic proofs of Theorem 2:
      (2a) Linearization at (0,0) unaffected by kappa*u^2; tr(J) < 0, det(J) > 0.
      (2b) Exact critical diffusion ratio rho_crit = (c / a^2) * (sqrt(b) + sqrt(b - a))^2.
      (2c) Exact passband endpoints det(J - mu_pm * D) === 0.
      (2d) Exact stationarity d(sigma)/d(mu)|_{mu*} === 0 AND strict concavity d^2(sigma)/d(mu)^2 < 0!
    """
    a, b, c, s, kappa = sp.symbols("a b c s kappa", positive=True)
    Du, Dv, mu, rho = sp.symbols("Du Dv mu rho", positive=True)
    u, v = sp.symbols("u v", real=True)

    f = a * u + kappa * u**2 - s * u**3 - b * v
    h = c * (u - v)
    J = sp.Matrix([[sp.diff(f, u), sp.diff(f, v)], [sp.diff(h, u), sp.diff(h, v)]]).subs({u: 0, v: 0})
    assert J == sp.Matrix([[a, -b], [c, -c]])
    assert sp.diff(J, kappa) == sp.zeros(2, 2)

    delta = sp.symbols("delta", positive=True)
    b_sub = a + delta
    disc_rho = (rho * a - c) ** 2 - 4 * rho * c * (b_sub - a)
    rho_crit_formula = (c / a**2) * (sp.sqrt(b_sub) + sp.sqrt(delta)) ** 2
    assert sp.simplify(disc_rho.subs(rho, rho_crit_formula)) == 0

    D_mat = sp.diag(Du, Dv)
    det_k = sp.det(J - mu * D_mat)
    B_coef = Dv * a - Du * c
    disc_mu = B_coef**2 - 4 * Du * Dv * c * (b - a)
    mu_plus = (B_coef + sp.sqrt(disc_mu)) / (2 * Du * Dv)
    mu_minus = (B_coef - sp.sqrt(disc_mu)) / (2 * Du * Dv)
    assert sp.simplify(det_k.subs(mu, mu_plus)) == 0
    assert sp.simplify(det_k.subs(mu, mu_minus)) == 0

    # Peak wavenumber mu*: verify BOTH d(sigma)/d(mu) === 0 AND d^2(sigma)/d(mu)^2 < 0!
    eps = sp.symbols("eps", positive=True)
    Dv_pos = Du + eps
    tr_k = (a - c) - (Du + Dv_pos) * mu
    radicand = ((a + c) + (Dv_pos - Du) * mu) ** 2 - 4 * b * c
    sigma = sp.Rational(1, 2) * (tr_k + sp.sqrt(radicand))
    mu_star = (sp.sqrt(b * c) * (Dv_pos + Du) / sp.sqrt(Du * Dv_pos) - (a + c)) / (Dv_pos - Du)
    rad_at_star = sp.simplify(radicand.subs(mu, mu_star))
    expected_rad = b * c * eps**2 / (Du * Dv_pos)
    assert sp.simplify(rad_at_star - expected_rad) == 0

    sqrt_rad_star = sp.sqrt(b * c) * eps / sp.sqrt(Du * Dv_pos)
    dsigma_val = sp.simplify(
        sp.Rational(1, 2)
        * (-(Du + Dv_pos) + (Dv_pos - Du) * ((a + c) + (Dv_pos - Du) * mu_star) / sqrt_rad_star)
    )
    assert dsigma_val == 0

    # Second derivative d^2(sigma)/d(mu)^2 = -2*b*c*(Dv - Du)^2 / radicand^(3/2) < 0 strictly!
    d2sigma = sp.simplify(sp.diff(sigma, mu, 2))
    expected_d2 = -2 * b * c * eps**2 / (radicand ** sp.Rational(3, 2))
    assert sp.simplify(d2sigma - expected_d2) == 0
    d2_at_star = sp.simplify(-2 * b * c * eps**2 / (sqrt_rad_star**3))
    assert d2_at_star.is_negative is True, f"d2sigma not strictly negative: {d2_at_star}"

    return {
        "jacobian_exact_independent_of_kappa": True,
        "rho_crit_exact_root": True,
        "mu_pm_exact_roots": True,
        "mu_star_exact_strict_global_max": True,
    }


def prove_theorem3_and_4_symbolic() -> dict[str, bool]:
    """Symbolic proofs of Proposition 1 (mode-entry thresholds) & Theorem 4 (all 4 invariant-box faces)."""
    nu2_0, mu_p = sp.symbols("nu2_0 mu_p", positive=True)
    # Closed-neighborhood g_B^{-2} threshold & localized boundary g_B^{-3/2} threshold
    g_unif = sp.sqrt(nu2_0 / mu_p)
    g_loc = (nu2_0 / mu_p) ** sp.Rational(2, 3)
    assert sp.simplify(nu2_0 / (g_unif**2) - mu_p) == 0
    assert sp.simplify(nu2_0 / (g_loc ** sp.Rational(3, 2)) - mu_p) == 0

    # Theorem 4: All 4 boundary faces of [-U, U]^{2n} for S_max >= 0 (including S_max = 0!)
    a, b, c, s, U = sp.symbols("a b c s U", positive=True)
    kappa, S_max = sp.symbols("kappa S_max", nonnegative=True)
    u_gap, v_gap, S_gap = sp.symbols("u_gap v_gap S_gap", nonnegative=True)

    P = s * U**3 - kappa * U**2 - (a + b) * U - S_max
    assert sp.simplify(P.subs(U, 0) + S_max) == 0

    # Face 1 (u = +U, v = -U + v_gap, S = S_max - S_gap): drift = -P - b*v_gap - S_gap <= 0 at P=0
    upper_u = sp.simplify(a * U + kappa * U**2 - s * U**3 - b * (-U + v_gap) + (S_max - S_gap))
    assert sp.simplify(upper_u - (-P - b * v_gap - S_gap)) == 0
    assert sp.simplify((-b * v_gap - S_gap)).is_nonpositive is True

    # Face 2 (u = -U, v = U - v_gap, S = -S_max + S_gap): drift = P + 2*kappa*U^2 + b*v_gap + S_gap >= 0 at P=0
    lower_u = sp.simplify(
        a * (-U) + kappa * (-U) ** 2 - s * (-U) ** 3 - b * (U - v_gap) + (-S_max + S_gap)
    )
    assert sp.simplify(lower_u - (P + 2 * kappa * U**2 + b * v_gap + S_gap)) == 0
    assert sp.simplify(2 * kappa * U**2 + b * v_gap + S_gap).is_nonnegative is True

    # Face 3 (v = +U, u = U - u_gap): h(u, +U) = c*(u - U) = -c*u_gap <= 0
    upper_v = sp.simplify(c * ((U - u_gap) - U))
    assert upper_v == -c * u_gap and upper_v.is_nonpositive is True

    # Face 4 (v = -U, u = -U + u_gap): h(u, -U) = c*(u + U) = +c*u_gap >= 0
    lower_v = sp.simplify(c * ((-U + u_gap) - (-U)))
    assert lower_v == c * u_gap and lower_v.is_nonnegative is True

    return {
        "prop1_unif_and_loc_thresholds": True,
        "theorem4_all_four_faces_verified": True,
    }


def run_all_symbolic_proofs() -> dict[str, dict[str, bool]]:
    res = {
        "theorem1": prove_theorem1_symbolic(),
        "theorem2": prove_theorem2_symbolic(),
        "prop1_and_theorem4": prove_theorem3_and_4_symbolic(),
    }
    print("[Symbolic Proofs] All SymPy machine-checked identities & inequalities VERIFIED:")
    for k, v in res.items():
        print(f"  - {k}: {all(v.values())} ({list(v.keys())})")
    return res


if __name__ == "__main__":
    run_all_symbolic_proofs()
