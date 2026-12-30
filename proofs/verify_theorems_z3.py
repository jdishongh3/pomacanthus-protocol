"""Z3 5.5.0 Nonlinear Real-Arithmetic (nlsat) SMT Proofs of POMACANTHUS Algebraic & Real-Valued Cores.

Author: Jacob Dishongh

Every proof checks `z3.unsat` on the NEGATION of the universally quantified real-arithmetic
statement over ALL real numbers (Tarski-decidable real closed field arithmetic), guaranteeing
zero counterexamples exist anywhere in R^k for each checked algebraic/per-edge/scalar lemma.
"""

from __future__ import annotations

import z3


def _assert_unsat(name: str, solver: z3.Solver) -> None:
    res = solver.check()
    if res != z3.unsat:
        model = solver.model() if res == z3.sat else None
        raise AssertionError(f"Z3 proof FAILED for {name}: status={res}, counterexample={model}")
    print(f"  [Z3 UNSAT = PROVED] {name}")


def prove_z3_theorem1_sharp_ceiling_and_edge_monotonicity() -> None:
    """Theorem 1.2 (Sharp <= 2/g_min^2 Cauchy-Schwarz Ceiling) & 1.3 (2-Node Edge Rayleigh Monotonicity)."""
    # 1.2a (Sharp Cauchy-Schwarz edge coefficient bound):
    # For all m_i, m_j, g_i, g_j, g_min > 0 with g_i, g_j >= g_min, s_g^2 = g_i * g_j:
    #   2*(m_i*g_i + m_j*g_j) / ((m_i + m_j) * g_i * g_j * s_g) <= 2 / g_min^2
    # Combined with Cauchy-Schwarz (x_i - x_j)^2 <= (1/M_i + 1/M_j)(M_i x_i^2 + M_j x_j^2)
    # and sum_{j~i} w_ij/max(d_i, d_j) <= 1, this yields the SHARP universal ceiling mu_max(t) <= 2/g_min(t)^2!
    s = z3.Solver()
    m_i, m_j, g_i, g_j, g_min, s_g = z3.Reals("m_i m_j g_i g_j g_min s_g")
    s.add(m_i > 0, m_j > 0, g_min > 0, g_i >= g_min, g_j >= g_min, s_g > 0, s_g * s_g == g_i * g_j)
    coeff = (2 * (m_i * g_i + m_j * g_j)) / ((m_i + m_j) * g_i * g_j * s_g)
    s.add(coeff > 2 / (g_min * g_min))
    _assert_unsat("Theorem 1.2 (Sharp Cauchy-Schwarz Ceiling): edge coeff <= 2 / g_min^2", s)

    # 1.2b (Per-edge diagonal dominance b_ii < 2 / g_min^2, needed for Theorem 4 discrete box invariance):
    sd = z3.Solver()
    m_i, m_j, w, d_i, d_j, g_i, g_j, g_min, s_g = z3.Reals("m_i m_j w d_i d_j g_i g_j g_min s_g")
    d_max = z3.If(d_i >= d_j, d_i, d_j)
    sd.add(m_i > 0, m_j > 0, w > 0, d_i >= w, d_j > 0, g_min > 0, g_i >= g_min, g_j >= g_min)
    sd.add(s_g > 0, s_g * s_g == g_i * g_j)
    lhs = (1 / (m_i * g_i)) * (w / d_max) * (2 * m_i * m_j / (m_i + m_j)) / s_g
    rhs = (2 / (g_min * g_min)) * (w / d_i)
    sd.add(lhs >= rhs)
    _assert_unsat("Theorem 1.2 (Diagonal Term Bound): c_ij / M_i < (2 / g_min^2) * (w_ij / d_i)", sd)

    # 1.3 (2-Node Single-Edge Rayleigh Quotient Monotonicity):
    s2 = z3.Solver()
    g1, g2, g1p, g2p, sg, sgp = z3.Reals("g1 g2 g1p g2p sg sgp")
    m1, m2, w12, x1, x2 = z3.Reals("m1 m2 w12 x1 x2")
    s2.add(g1 >= 1, g2 >= 1, g1p >= g1, g2p >= g2)
    s2.add(sg > 0, sg * sg == g1 * g2, sgp > 0, sgp * sgp == g1p * g2p)
    s2.add(m1 > 0, m2 > 0, w12 > 0, z3.Or(x1 != 0, x2 != 0))
    R = (w12 / sg) * (x1 - x2) ** 2 / (m1 * g1 * x1**2 + m2 * g2 * x2**2)
    Rp = (w12 / sgp) * (x1 - x2) ** 2 / (m1 * g1p * x1**2 + m2 * g2p * x2**2)
    s2.add(Rp > R)
    _assert_unsat("Theorem 1.3 (2-Node Edge Rayleigh Monotonicity): R(g') <= R(g)", s2)


def prove_z3_theorem2_turing_passband_and_peak() -> None:
    """Theorem 2: Continuous passband iff rho > rho_crit, Dv > Du, and peak mode mu* in (mu_-, mu_+)."""
    # Direction 1 (Necessity): rho <= rho_crit => det(J - mu*D) >= 0 for ALL mu > 0
    s1 = z3.Solver()
    sb, sba, c, Du, Dv, mu = z3.Reals("sb sba c Du Dv mu")
    a = sb * sb - sba * sba
    b = sb * sb
    rho = Dv / Du
    rho_crit = (c / (a * a)) * (sb + sba) ** 2
    s1.add(sb > 0, sba > 0, a > 0, c > a, b > c, Du > 0, Dv > 0, mu > 0)
    s1.add(rho <= rho_crit)
    det_k = Du * Dv * mu * mu - (Dv * a - Du * c) * mu + c * (b - a)
    s1.add(det_k < 0)
    _assert_unsat("Theorem 2 (Continuous Necessity): rho <= rho_crit => det(J_k) >= 0 for all mu > 0", s1)

    # Direction 2 (Sufficiency + Peak Mode Inside Passband):
    # If rho > rho_crit, then:
    #   (i)  Dv > Du (since rho_crit > bc/a^2 > 1),
    #   (ii) X(mu*) = sqrt(bc)*(Dv+Du)/sqrt(Du*Dv) > a+c => mu* > 0,
    #   (iii) radicand Delta(mu*) > 0 (real distinct eigenvalues at mu*),
    #   (iv) det(J - mu* D) < 0 (hence mu_minus < mu* < mu_plus and sigma(mu*) > 0!).
    s2 = z3.Solver()
    sb, sba, sc, sDu, sDv = z3.Reals("sb sba sc sDu sDv")
    a = sb * sb - sba * sba
    b = sb * sb
    c = sc * sc
    Du = sDu * sDu
    Dv = sDv * sDv
    rho = Dv / Du
    rho_crit = (c / (a * a)) * (sb + sba) ** 2
    s2.add(sb > 0, sba > 0, sc > 0, sDu > 0, sDv > 0, a > 0, c > a, b > c)
    s2.add(rho > rho_crit)
    # Check Dv > Du, mu* > 0, det(J - mu* D) < 0
    X_star = (sb * sc) * (Dv + Du) / (sDu * sDv)
    mu_star = (X_star - (a + c)) / (Dv - Du)
    det_star = Du * Dv * mu_star * mu_star - (Dv * a - Du * c) * mu_star + c * (b - a)
    rad_star = X_star * X_star - 4 * b * c
    s2.add(z3.Or(Dv <= Du, mu_star <= 0, rad_star <= 0, det_star >= 0))
    _assert_unsat(
        "Theorem 2 (Continuous Sufficiency & Peak Mode): rho > rho_crit => Dv>Du, mu* in (mu_-, mu_+), Delta(mu*)>0",
        s2,
    )


def prove_z3_proposition1_mode_entry_thresholds() -> None:
    """Proposition 1: Both closed-neighborhood g_B^-2 and localized boundary g_B^-3/2 mode-entry bounds."""
    # (a) Closed-neighborhood growth g_B^-2 threshold
    s1 = z3.Solver()
    nu2, mu_p, g_B, g_split = z3.Reals("nu2 mu_p g_B g_split")
    s1.add(nu2 > 0, mu_p > 0, g_B > 0, g_split > 0, g_split * g_split == nu2 / mu_p)
    s1.add(((nu2 / (g_B * g_B)) < mu_p) != (g_B > g_split))
    _assert_unsat("Proposition 1a (Closed-Neighborhood Threshold): nu2/g_B^2 < mu_+ <=> g_B > sqrt(nu2/mu_+)", s1)

    # (b) Localized boundary-edge scaling: for g_i >= g_B >= 1, g_j >= 1, s_g^2 = g_i * g_j, s_B^2 = g_B:
    #     1 / (g_i * sqrt(g_i * g_j)) <= 1 / g_B^(3/2) AND interior 1 / (g_i * g_B) <= 1 / g_B^(3/2)
    s2 = z3.Solver()
    g_i, g_j, g_B, s_g, s_B = z3.Reals("g_i g_j g_B s_g s_B")
    s2.add(g_B >= 1, g_i >= g_B, g_j >= 1, s_g > 0, s_g * s_g == g_i * g_j, s_B > 0, s_B * s_B == g_B)
    # Boundary ratio vs g_B^{-3/2} = 1 / (g_B * s_B)
    s2.add(1 / (g_i * s_g) > 1 / (g_B * s_B))
    _assert_unsat("Proposition 1b (Localized Boundary Scaling): g_i>=g_B>=1, g_j>=1 => 1/(g_i*sqrt(g_i*g_j)) <= g_B^{-3/2}", s2)


def prove_z3_theorem4_continuous_and_discrete_box_invariance() -> None:
    """Theorem 4: All 4 continuous box faces AND exact discrete explicit-Euler positive invariance."""
    # 4a: Continuous 4-face inward reaction drift
    s = z3.Solver()
    a, b, c, s_p, kappa, Smax, U, v, u_val, S = z3.Reals("a b c s_p kappa Smax U v u_val S")
    s.add(a > 0, b > a, c > a, s_p > 0, kappa >= 0, Smax >= 0, U > 0)
    s.add(s_p * U**3 - kappa * U**2 - (a + b) * U - Smax == 0)
    s.add(v >= -U, v <= U, u_val >= -U, u_val <= U, S >= -Smax, S <= Smax)

    drift_u_hi = a * U + kappa * U**2 - s_p * U**3 - b * v + S
    drift_u_lo = a * (-U) + kappa * (-U) ** 2 - s_p * (-U) ** 3 - b * v + S
    drift_v_hi = c * (u_val - U)
    drift_v_lo = c * (u_val - (-U))

    s.add(z3.Or(drift_u_hi > 0, drift_u_lo < 0, drift_v_hi > 0, drift_v_lo < 0))
    _assert_unsat("Theorem 4a (Continuous 4-Face Inward Drift): all 4 faces of [-U_max, U_max]^{2n}", s)

    # 4b: Exact graph-independent DISCRETE explicit-Euler positive invariance!
    # Under dt <= min(1/(2*Dv/g_min^2 + c), 1/(2*Du/g_min^2 + 3*s*U^2 + 2*kappa*U - a)),
    # with 0 <= b_ii <= 2/g_min^2, neighbor average u_bar, v_bar in [-U, U], g_new >= g_old >= g_min >= 1:
    #   u_next = (g_old / g_new) * ((1 - dt*Du*b_ii)*u + dt*Du*b_ii*u_bar + dt*(a*u + kappa*u^2 - s*u^3 - b*v + S))
    #   v_next = (g_old / g_new) * ((1 - dt*Dv*b_ii - dt*c)*v + dt*Dv*b_ii*v_bar + dt*c*u)
    # Prove |u_next| <= U AND |v_next| <= U for ALL R_{>0} parameters!
    # First prove psi'(u) >= 0 on [-U, U] under the step bound (monotone reaction-diagonal map):
    s_psi = z3.Solver()
    a, b, c, s_p, kappa, Smax, U, Du, Dv, g_min, b_ii, dt, u = z3.Reals(
        "a b c s_p kappa Smax U Du Dv g_min b_ii dt u"
    )
    s_psi.add(a > 0, c > a, b > c, s_p > 0, kappa >= 0, Smax >= 0, U > 0, Du > 0, Dv > 0)
    s_psi.add(g_min >= 1, b_ii >= 0, b_ii <= 2 / (g_min * g_min), dt > 0)
    s_psi.add(s_p * U**3 - kappa * U**2 - (a + b) * U - Smax == 0)
    s_psi.add(u >= -U, u <= U)
    # Step bound condition:
    s_psi.add(dt * (2 * Du / (g_min * g_min) + 3 * s_p * U**2 + 2 * kappa * U - a) <= 1)
    # psi'(u) = 1 - dt*Du*b_ii + dt*(a + 2*kappa*u - 3*s_p*u^2)
    psi_prime = 1 - dt * Du * b_ii + dt * (a + 2 * kappa * u - 3 * s_p * u * u)
    s_psi.add(psi_prime < 0)
    _assert_unsat("Theorem 4b (Discrete Monotonicity): psi'(u) >= 0 on [-U_max, U_max] under exact dt bound", s_psi)

    # Since psi is non-decreasing on [-U, U], psi(-U) <= psi(u) <= psi(+U); verify endpoints keep |u_next|, |v_next| <= U:
    s_end = z3.Solver()
    a, b, c, s_p, kappa, Smax, U, Du, Dv, g_min, b_ii, dt = z3.Reals(
        "a b c s_p kappa Smax U Du Dv g_min b_ii dt"
    )
    u_bar, v_bar, u_v, v_v, S, g_old, g_new = z3.Reals("u_bar v_bar u_v v_v S g_old g_new")
    s_end.add(a > 0, c > a, b > c, s_p > 0, kappa >= 0, Smax >= 0, U > 0, Du > 0, Dv > 0)
    s_end.add(g_min >= 1, g_old >= g_min, g_new >= g_old, b_ii >= 0, b_ii <= 2 / (g_min * g_min), dt > 0)
    s_end.add(s_p * U**3 - kappa * U**2 - (a + b) * U - Smax == 0)
    s_end.add(dt * (2 * Dv / (g_min * g_min) + c) <= 1)
    s_end.add(dt * (2 * Du / (g_min * g_min) + 3 * s_p * U**2 + 2 * kappa * U - a) <= 1)
    s_end.add(u_bar >= -U, u_bar <= U, v_bar >= -U, v_bar <= U)
    s_end.add(u_v >= -U, u_v <= U, v_v >= -U, v_v <= U, S >= -Smax, S <= Smax)
    # Upper & lower bounds for u_next via psi(+U) and psi(-U):
    psi_hi = (1 - dt * Du * b_ii) * U + dt * (a * U + kappa * U**2 - s_p * U**3)
    psi_lo = (1 - dt * Du * b_ii) * (-U) + dt * (a * (-U) + kappa * (-U) ** 2 - s_p * (-U) ** 3)
    u_next_hi = (g_old / g_new) * (psi_hi + dt * Du * b_ii * u_bar + dt * (-b * v_v + S))
    u_next_lo = (g_old / g_new) * (psi_lo + dt * Du * b_ii * u_bar + dt * (-b * v_v + S))
    v_next = (g_old / g_new) * ((1 - dt * Dv * b_ii - dt * c) * v_v + dt * Dv * b_ii * v_bar + dt * c * u_v)
    s_end.add(z3.Or(u_next_hi > U, u_next_lo < -U, v_next > U, v_next < -U))
    _assert_unsat("Theorem 4c (Discrete Positive Invariance): |u^{k+1}| <= U_max and |v^{k+1}| <= U_max", s_end)


def prove_z3_theorem6_async_and_mitosis() -> None:
    """Theorem 6: Real-valued single-edge send/recv/metric-dilution & mitosis conservation."""
    s = z3.Solver()
    Ui, Uj, PhiS, PhiA, delta, PhiRx = z3.Reals("Ui Uj PhiS PhiA delta PhiRx")
    m_i, g_old, g_new, u_i = z3.Reals("m_i g_old g_new u_i")
    m_a, m_b, g, u = z3.Reals("m_a m_b g u")
    s.add(m_i > 0, g_old > 0, g_new > 0)
    tot0 = Ui + Uj + (PhiS - PhiA)
    tot_after_send = (Ui - delta) + Uj + ((PhiS + delta) - PhiA)
    tot_after_recv = Ui + (Uj + (PhiRx - PhiA)) + (PhiS - PhiRx)
    # Local metric dilution: u_new = (m_i * g_old * u_i) / (m_i * g_new) => (m_i * g_new) * u_new == m_i * g_old * u_i
    u_dil = (m_i * g_old * u_i) / (m_i * g_new)
    dil_diff = (m_i * g_new) * u_dil - (m_i * g_old * u_i)
    mit_diff = (m_a * g * u + m_b * g * u) - ((m_a + m_b) * g * u)
    s.add(z3.Or(tot_after_send != tot0, tot_after_recv != tot0, dil_diff != 0, mit_diff != 0))
    _assert_unsat("Theorem 6 (Single-Edge Async + Dilution + Mitosis): exact conservation over R", s)


def run_all_z3_proofs() -> None:
    print("[Z3 5.5.0 nlsat] Running complete nonlinear real-arithmetic SMT proofs:")
    prove_z3_theorem1_sharp_ceiling_and_edge_monotonicity()
    prove_z3_theorem2_turing_passband_and_peak()
    prove_z3_proposition1_mode_entry_thresholds()
    prove_z3_theorem4_continuous_and_discrete_box_invariance()
    prove_z3_theorem6_async_and_mitosis()
    print("[Z3 5.5.0 nlsat] ALL 11 REAL-ARITHMETIC SMT PROOFS VERIFIED (UNSAT).")


if __name__ == "__main__":
    run_all_z3_proofs()
