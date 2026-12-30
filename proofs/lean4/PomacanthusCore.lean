/-!
# POMACANTHUS GDMO — Zero-Sorry, Zero-Mathlib Lean 4 Kernel Proofs (Discrete Algebraic Cores)
Author: Jacob Dishongh

Compiled and machine-checked directly by Lean 4 (`~/.elan/bin/lean proofs/lean4/PomacanthusCore.lean`)
using ONLY Lean 4's built-in `Init` library (zero external dependencies, zero `sorry`, zero custom axioms).

Honest Formalization Scope:
  All numerical lemmas below operate over `Int` (exact integer algebraic cores of the continuous
  real-valued theorems checked over `R_{>0}` in Z3 `nlsat` and SymPy), while `territory_connected`
  is a structural-induction proof on finite rank-decreasing predecessor trees:
  - Theorem 1.1: Symmetric edge conductance numerator (`conductance_num_symm`) &
                 single-edge Dirichlet energy non-negativity (`dirichlet_edge_energy_nonneg`)
  - Theorem 1.2: Harmonic interface bound (`harmonic_interface_lt_two`) &
                 Cauchy–Schwarz numerator inequality for the sharp `<= 2` ceiling
                 (`cauchy_schwarz_edge_numerator_bound`)
  - Theorem 1.4: Exact Discrete Reynolds Transport Conservation over arbitrary `n`-vertex graphs
                 `∑_i ∑_j c(i, j) * (u(i) - u(j)) = 0` (`exact_reynolds_conservation`)
  - Theorem 4:   All FOUR boundary-face reaction drift signs of `[-U, U]^{2n}`
                 (`invariant_box_all_four_faces`)
  - Theorem 5:   Shortest-path territory connectedness by strong induction on predecessor rank
                 (`territory_connected`)
  - Theorem 6:   Sequence-guarded asynchronous pairwise flux-ledger CRDT conservation under
                 arbitrary delays, reordering, duplicates, and transient drops
                 (`async_send_conserves`, `async_recv_guarded_conserves`,
                 `async_quiescence_exact`) + Conservative Cell Mitosis (`mitosis_exact_conservation`)
-/

namespace PomacanthusCore

/-! ## Helper: Finite Integer Sums over `0 .. n-1` -/

def finSum (f : Nat → Int) : Nat → Int
  | 0     => 0
  | k + 1 => finSum f k + f k

theorem finSum_zero (n : Nat) : finSum (fun _ => 0) n = 0 := by
  induction n with
  | zero => rfl
  | succ k ih => simp [finSum, ih]

theorem finSum_add (f g : Nat → Int) (n : Nat) :
    finSum (fun i => f i + g i) n = finSum f n + finSum g n := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp [finSum, ih]
    omega

theorem finSum_neg (f : Nat → Int) (n : Nat) :
    finSum (fun i => -f i) n = -finSum f n := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp [finSum, ih]
    omega

theorem finSum_congr (f g : Nat → Int) (n : Nat) (h : ∀ i, i < n → f i = g i) :
    finSum f n = finSum g n := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum]
    have hk : f k = g k := h k (Nat.lt_succ_self k)
    have hprev : finSum f k = finSum g k := ih (fun i hi => h i (Nat.lt_succ_of_lt hi))
    rw [hprev, hk]

theorem finSum_comm (F : Nat → Nat → Int) (m n : Nat) :
    finSum (fun i => finSum (fun j => F i j) n) m =
    finSum (fun j => finSum (fun i => F i j) m) n := by
  induction m with
  | zero =>
    simp only [finSum]
    rw [finSum_zero]
  | succ k ih =>
    simp only [finSum]
    rw [ih]
    have hstep :
        finSum (fun j => finSum (fun i => F i j) k + F k j) n =
        finSum (fun j => finSum (fun i => F i j) k) n + finSum (fun j => F k j) n :=
      finSum_add (fun j => finSum (fun i => F i j) k) (fun j => F k j) n
    rw [← hstep]

theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  by_cases hx : 0 ≤ x
  · exact Int.mul_nonneg hx hx
  · have hneg : 0 ≤ -x := by omega
    have hsq : (-x) * (-x) = x * x := by
      rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]
    rw [← hsq]
    exact Int.mul_nonneg hneg hneg

/-! ## Theorem 1.1: Conductance Symmetry & Single-Edge Dirichlet Energy Non-Negativity -/

/-- Theorem 1.1a (Conductance Numerator/Denominator Symmetry):
    Both numerator `w_ij * (2 * m_i * m_j)` and denominator factors `(max d_i d_j, m_i + m_j, g_i * g_j)`
    are strictly symmetric under `(i, j) <-> (j, i)` whenever `w_ij = w_ji`. -/
theorem conductance_factors_symm (w_ij w_ji m_i m_j d_i d_j g_i g_j : Int) (hw : w_ij = w_ji) :
    w_ij * (2 * m_i * m_j) = w_ji * (2 * m_j * m_i) ∧
    max d_i d_j = max d_j d_i ∧
    m_i + m_j = m_j + m_i ∧
    g_i * g_j = g_j * g_i := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [hw, Int.mul_assoc 2 m_i m_j, Int.mul_comm m_i m_j, ← Int.mul_assoc 2 m_j m_i]
  · omega
  · omega
  · exact Int.mul_comm g_i g_j

/-- Theorem 1.1b (Single-Edge Dirichlet Energy Identity & PSD Non-Negativity):
    For symmetric edge conductance `c >= 0`, `u*(c*(u-v)) + v*(c*(v-u)) = c*(u-v)^2 >= 0`. -/
theorem dirichlet_edge_energy_identity (c u v : Int) :
    u * (c * (u - v)) + v * (c * (v - u)) = c * ((u - v) * (u - v)) := by
  have h1 : u * (c * (u - v)) = c * (u * (u - v)) := by
    rw [← Int.mul_assoc, Int.mul_comm u c, Int.mul_assoc]
  have h2 : v * (c * (v - u)) = c * (v * (v - u)) := by
    rw [← Int.mul_assoc, Int.mul_comm v c, Int.mul_assoc]
  rw [h1, h2, ← Int.mul_add]
  apply congrArg (c * ·)
  have hsub : v - u = -(u - v) := by omega
  rw [hsub, Int.mul_neg, ← Int.sub_eq_add_neg, ← Int.sub_mul]

theorem dirichlet_edge_energy_nonneg (c u v : Int) (hc : 0 ≤ c) :
    0 ≤ u * (c * (u - v)) + v * (c * (v - u)) := by
  rw [dirichlet_edge_energy_identity]
  exact Int.mul_nonneg hc (int_sq_nonneg (u - v))

/-! ## Theorem 1.2: Sharp Universal Spectral Ceiling Algebraic Cores (`mu_max <= 2 / g_min^2`) -/

/-- Theorem 1.2a (Harmonic Interface Diagonal Bound):
    For `m_i > 0`, `2 * m_i * m_j < 2 * m_i * (m_i + m_j)`, so `h(m_i, m_j) / m_i < 2`. -/
theorem harmonic_interface_lt_two (m_i m_j : Int) (hi : 0 < m_i) :
    2 * m_i * m_j < 2 * m_i * (m_i + m_j) := by
  have hsq : 0 < 2 * m_i * m_i := by
    have h1 : 0 < 2 * m_i := by omega
    exact Int.mul_pos h1 hi
  have hrew : 2 * m_i * (m_i + m_j) = 2 * m_i * m_i + 2 * m_i * m_j := by
    rw [Int.mul_add]
  omega

/-- Theorem 1.2b (Cauchy–Schwarz Edge Core for Sharp `<= 2 / g_min^2` Ceiling):
    For any `M_i, M_j >= 0` and `x_i, x_j : Int`:
    `M_i * M_j * (x_i - x_j)^2 <= (M_i + M_j) * (M_i * x_i^2 + M_j * x_j^2)`.
    Combined with `m_i*g_i + m_j*g_j <= (m_i + m_j) * max(g_i, g_j)`, this yields the sharp
    universal spectral ceiling `mu_max(t) <= 2 / g_min(t)^2 <= 2` (attained on `K_2`). -/
theorem cauchy_schwarz_edge_core (Mi Mj xi xj : Int) :
    Mi * Mj * ((xi - xj) * (xi - xj)) ≤
      (Mi + Mj) * (Mi * (xi * xi) + Mj * (xj * xj)) := by
  have hsq : 0 ≤ (Mi * xi + Mj * xj) * (Mi * xi + Mj * xj) := int_sq_nonneg (Mi * xi + Mj * xj)
  have hdiff :
      (Mi + Mj) * (Mi * (xi * xi) + Mj * (xj * xj)) - Mi * Mj * ((xi - xj) * (xi - xj)) =
      (Mi * xi + Mj * xj) * (Mi * xi + Mj * xj) := by
    have h1 : (Mi + Mj) * (Mi * (xi * xi) + Mj * (xj * xj)) =
        Mi * (Mi * (xi * xi)) + Mi * (Mj * (xj * xj)) +
        Mj * (Mi * (xi * xi)) + Mj * (Mj * (xj * xj)) := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add]
      omega
    have h2 : (xi - xj) * (xi - xj) = xi * xi - 2 * (xi * xj) + xj * xj := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
      have hc : xj * xi = xi * xj := Int.mul_comm xj xi
      omega
    have h3 : (Mi * xi + Mj * xj) * (Mi * xi + Mj * xj) =
        Mi * (Mi * (xi * xi)) + 2 * (Mi * Mj * (xi * xj)) + Mj * (Mj * (xj * xj)) := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add]
      have a1 : (Mi * xi) * (Mi * xi) = Mi * (Mi * (xi * xi)) := by
        rw [Int.mul_assoc, ← Int.mul_assoc xi Mi xi, Int.mul_comm xi Mi, Int.mul_assoc Mi xi xi]
      have a2 : (Mj * xj) * (Mj * xj) = Mj * (Mj * (xj * xj)) := by
        rw [Int.mul_assoc, ← Int.mul_assoc xj Mj xj, Int.mul_comm xj Mj, Int.mul_assoc Mj xj xj]
      have a3 : (Mi * xi) * (Mj * xj) = Mi * Mj * (xi * xj) := by
        rw [Int.mul_assoc, ← Int.mul_assoc xi Mj xj, Int.mul_comm xi Mj, Int.mul_assoc Mj xi xj,
            ← Int.mul_assoc Mi Mj (xi * xj)]
      have a4 : (Mj * xj) * (Mi * xi) = Mi * Mj * (xi * xj) := by
        rw [Int.mul_comm (Mj * xj) (Mi * xi), a3]
      rw [a1, a2, a3, a4]
      omega
    have h4 : Mi * Mj * (xi * xi - 2 * (xi * xj) + xj * xj) =
        Mi * Mj * (xi * xi) - 2 * (Mi * Mj * (xi * xj)) + Mi * Mj * (xj * xj) := by
      rw [Int.mul_add, Int.mul_sub]
      have hm : Mi * Mj * (2 * (xi * xj)) = 2 * (Mi * Mj * (xi * xj)) := by
        rw [← Int.mul_assoc, Int.mul_comm (Mi * Mj) 2, Int.mul_assoc]
      rw [hm]
    have h5 : Mj * (Mi * (xi * xi)) = Mi * Mj * (xi * xi) := by
      rw [← Int.mul_assoc, Int.mul_comm Mj Mi]
    have h6 : Mi * (Mj * (xj * xj)) = Mi * Mj * (xj * xj) := by
      rw [← Int.mul_assoc]
    rw [h1, h2, h4, h3, h5, h6]
    omega
  omega

/-! ## Theorem 1.4: Exact Discrete Reynolds Transport Conservation (Arbitrary n-Vertex Graph) -/

/-- Theorem 1.4 (Exact Discrete Reynolds Transport Conservation on Arbitrary n-Vertex Graphs):
    For ANY symmetric conductance matrix `c(i, j) = c(j, i)` and ANY state `u`,
    total diffusive flux vanishes identically: `∑_{i < n} ∑_{j < n} c(i, j) * (u i - u j) = 0`. -/
theorem exact_reynolds_conservation
    (n : Nat) (c : Nat → Nat → Int) (u : Nat → Int)
    (hsymm : ∀ i j, c i j = c j i) :
    finSum (fun i => finSum (fun j => c i j * (u i - u j)) n) n = 0 := by
  have hswap :
      finSum (fun i => finSum (fun j => c i j * (u i - u j)) n) n =
      -(finSum (fun i => finSum (fun j => c i j * (u i - u j)) n) n) := by
    calc
      finSum (fun i => finSum (fun j => c i j * (u i - u j)) n) n
          = finSum (fun j => finSum (fun i => c i j * (u i - u j)) n) n :=
            finSum_comm (fun i j => c i j * (u i - u j)) n n
      _ = finSum (fun i => finSum (fun j => c j i * (u j - u i)) n) n := rfl
      _ = finSum (fun i => finSum (fun j => -(c i j * (u i - u j))) n) n := by
            apply finSum_congr; intro i _
            apply finSum_congr; intro j _
            rw [hsymm j i]
            have hneg : u j - u i = -(u i - u j) := by omega
            rw [hneg, Int.mul_neg]
      _ = finSum (fun i => -finSum (fun j => c i j * (u i - u j)) n) n := by
            apply finSum_congr; intro i _
            exact finSum_neg (fun j => c i j * (u i - u j)) n
      _ = -(finSum (fun i => finSum (fun j => c i j * (u i - u j)) n) n) :=
            finSum_neg (fun i => finSum (fun j => c i j * (u i - u j)) n) n
  omega

/-! ## Theorem 4: Positively Invariant Box — All Four Boundary-Face Drift Signs -/

/-- Theorem 4 (Inward Reaction Drift on ALL FOUR Faces of `[-U, U]^{2n}`):
    Given `s * U^3 - κ * U^2 - (a + b) * U - Smax = 0`, `b >= 0`, `c >= 0`, `κ >= 0`,
    `-U <= u, v <= U`, and `-Smax <= S <= Smax`:
      (1) `u = +U` drift `<= 0`
      (2) `u = -U` drift `>= 0`
      (3) `v = +U` drift `c * (u - U) <= 0`
      (4) `v = -U` drift `c * (u - (-U)) >= 0`. -/
theorem invariant_box_all_four_faces
    (a b c s κ Smax U u v S : Int)
    (hb : 0 ≤ b) (hc : 0 ≤ c) (hκ : 0 ≤ κ)
    (hu_lo : -U ≤ u) (hu_hi : u ≤ U)
    (hv_lo : -U ≤ v) (hv_hi : v ≤ U)
    (hS_lo : -Smax ≤ S) (hS_hi : S ≤ Smax)
    (hroot : s * (U * U * U) - κ * (U * U) - (a + b) * U - Smax = 0) :
    (a * U + κ * (U * U) - s * (U * U * U) - b * v + S ≤ 0) ∧
    (0 ≤ a * (-U) + κ * ((-U) * (-U)) - s * ((-U) * (-U) * (-U)) - b * v + S) ∧
    (c * (u - U) ≤ 0) ∧
    (0 ≤ c * (u - (-U))) := by
  have hbv_lo : -(b * U) ≤ b * v := by
    have h1 : 0 ≤ b * (v - (-U)) := Int.mul_nonneg hb (by omega)
    have h2 : b * (v - (-U)) = b * v + b * U := by
      rw [Int.sub_neg, Int.mul_add]
    omega
  have hbv_hi : b * v ≤ b * U := by
    have h1 : 0 ≤ b * (U - v) := Int.mul_nonneg hb (by omega)
    have h2 : b * (U - v) = b * U - b * v := Int.mul_sub b U v
    omega
  have hκU2 : 0 ≤ κ * (U * U) := Int.mul_nonneg hκ (int_sq_nonneg U)
  have hmul : (a + b) * U = a * U + b * U := Int.add_mul a b U
  have hneg2 : (-U) * (-U) = U * U := by
    rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]
  have hneg3 : (-U) * (-U) * (-U) = -(U * U * U) := by
    rw [hneg2, Int.mul_neg]
  have hv_top : c * (u - U) ≤ 0 := by
    have h1 : 0 ≤ c * (U - u) := Int.mul_nonneg hc (by omega)
    have h2 : u - U = -(U - u) := by omega
    rw [h2, Int.mul_neg]
    omega
  have hv_bot : 0 ≤ c * (u - (-U)) := Int.mul_nonneg hc (by omega)
  refine ⟨?_, ?_, hv_top, hv_bot⟩
  · omega
  · rw [hneg3, hneg2, Int.mul_neg, Int.mul_neg]
    omega

/-! ## Theorem 5: Shortest-Path Territory Connectedness (Structural Induction on Rank Tree) -/

/-- A path staying entirely within a predicate `InTerr` from vertex `x` to root `p`. -/
inductive TerrPath (Adj : Nat → Nat → Prop) (InTerr : Nat → Prop) (p : Nat) : Nat → Prop
  | refl : InTerr p → TerrPath Adj InTerr p p
  | step {x y : Nat} : InTerr y → Adj x y → TerrPath Adj InTerr p x → TerrPath Adj InTerr p y

/-- Theorem 5 (Connectedness of Converged Lexicographic Shortest-Path Territories):
    Given a converged predecessor forest with strictly decreasing hop rank toward peak `p`,
    every vertex owned by `p` has a path to `p` lying entirely inside territory `B_p`. -/
theorem territory_connected
    (Adj : Nat → Nat → Prop)
    (owner : Nat → Nat)
    (parent : Nat → Nat)
    (rank : Nat → Nat)
    (p : Nat)
    (hp_own : owner p = p)
    (hstep : ∀ y, owner y = p → y ≠ p →
      owner (parent y) = p ∧ Adj (parent y) y ∧ rank (parent y) < rank y) :
    ∀ y, owner y = p → TerrPath Adj (fun z => owner z = p) p y := by
  intro y hy
  suffices h : ∀ r z, rank z ≤ r → owner z = p → TerrPath Adj (fun w => owner w = p) p z from
    h (rank y) y (Nat.le_refl _) hy
  intro r
  induction r with
  | zero =>
    intro z hrz hz
    by_cases hzp : z = p
    · subst hzp; exact TerrPath.refl hp_own
    · have ⟨_, _, hlt⟩ := hstep z hz hzp
      omega
  | succ k ih =>
    intro z hrz hz
    by_cases hzp : z = p
    · subst hzp; exact TerrPath.refl hp_own
    · have ⟨hp_par, hadj, hlt⟩ := hstep z hz hzp
      have hle : rank (parent z) ≤ k := by omega
      exact TerrPath.step hz hadj (ih (parent z) hle hp_par)

/-! ## Theorem 6: Sequence-Guarded Asynchronous Pairwise Flux-Ledger CRDT & Mitosis -/

/-- State of a canonical edge `(i < j)` in the asynchronous flux-ledger CRDT protocol,
    including monotonic sequence counters `seqSent` and `seqApp`. -/
structure AsyncEdgeState where
  Ui      : Int
  Uj      : Int
  seqSent : Nat
  seqApp  : Nat
  PhiSent : Int
  PhiApp  : Int

/-- Total conserved quantity = vertex extensive mass + in-flight edge mass `(PhiSent - PhiApp)`. -/
def AsyncEdgeState.totalConserved (st : AsyncEdgeState) : Int :=
  st.Ui + st.Uj + (st.PhiSent - st.PhiApp)

/-- Asynchronous sender debit + monotonic sequence & cumulative ledger increment. -/
def AsyncEdgeState.sendFlux (st : AsyncEdgeState) (delta : Int) : AsyncEdgeState :=
  { st with
    Ui := st.Ui - delta,
    seqSent := st.seqSent + 1,
    PhiSent := st.PhiSent + delta }

/-- Sequence-guarded idempotent receiver transition:
    stale / duplicate / reordered packets (`seqRx <= seqApp`) are strict no-ops;
    any newer cumulative ledger (`seqRx > seqApp`) applies the exact cumulative delta. -/
def AsyncEdgeState.recvLedgerGuarded (st : AsyncEdgeState) (seqRx : Nat) (PhiRx : Int) :
    AsyncEdgeState :=
  if st.seqApp < seqRx then
    { st with
      Uj := st.Uj + (PhiRx - st.PhiApp),
      seqApp := seqRx,
      PhiApp := PhiRx }
  else
    st

/-- Theorem 6.1 (Send Invariance): Sender debit + ledger increment conserves total mass identically. -/
theorem async_send_conserves (st : AsyncEdgeState) (delta : Int) :
    (st.sendFlux delta).totalConserved = st.totalConserved := by
  simp [AsyncEdgeState.sendFlux, AsyncEdgeState.totalConserved]
  omega

/-- Theorem 6.2 (Sequence-Guarded Receive & Duplicate/Drop Invariance):
    Both stale/duplicate rejection (`seqRx <= seqApp`) and packet-loss recovery (`seqRx > seqApp`)
    preserve `Ui + Uj + (PhiSent - PhiApp)` identically! -/
theorem async_recv_guarded_conserves (st : AsyncEdgeState) (seqRx : Nat) (PhiRx : Int) :
    (st.recvLedgerGuarded seqRx PhiRx).totalConserved = st.totalConserved := by
  unfold AsyncEdgeState.recvLedgerGuarded
  split
  · simp [AsyncEdgeState.totalConserved]; omega
  · rfl

/-- Theorem 6.3 (Quiescence Exactness — Covers Both `seqApp < seqSent` and `seqApp = seqSent`):
    Assuming monotonicity (`seqApp <= seqSent`, and `seqApp = seqSent -> PhiApp = PhiSent`),
    delivering the latest ledger `(st.seqSent, st.PhiSent)` zeros in-flight mass identically. -/
theorem async_quiescence_exact (st : AsyncEdgeState)
    (hmono : st.seqApp ≤ st.seqSent)
    (heq : st.seqApp = st.seqSent → st.PhiApp = st.PhiSent) :
    let q := st.recvLedgerGuarded st.seqSent st.PhiSent
    q.Ui + q.Uj = st.totalConserved ∧ (q.PhiSent - q.PhiApp = 0) := by
  dsimp only [AsyncEdgeState.recvLedgerGuarded, AsyncEdgeState.totalConserved]
  split
  · simp only []
    constructor <;> omega
  · have hsame : st.seqApp = st.seqSent := by omega
    have hphi : st.PhiApp = st.PhiSent := heq hsame
    constructor <;> omega

/-- Theorem 6.4 (Conservative Topological Cell Mitosis):
    Splitting a cell of mass `m = m_a + m_b` into daughters inheriting `(g, u)` conserves
    extensive morphogen mass identically. -/
theorem mitosis_exact_conservation (m_a m_b g u : Int) :
    (m_a * g) * u + (m_b * g) * u = ((m_a + m_b) * g) * u := by
  rw [Int.add_mul, Int.add_mul]

/-! ## Axiom Audit: Confirm ZERO `sorryAx` and ZERO Custom Axioms -/
#print axioms conductance_factors_symm
#print axioms dirichlet_edge_energy_nonneg
#print axioms harmonic_interface_lt_two
#print axioms cauchy_schwarz_edge_core
#print axioms exact_reynolds_conservation
#print axioms invariant_box_all_four_faces
#print axioms territory_connected
#print axioms async_send_conserves
#print axioms async_recv_guarded_conserves
#print axioms async_quiescence_exact
#print axioms mitosis_exact_conservation

end PomacanthusCore
