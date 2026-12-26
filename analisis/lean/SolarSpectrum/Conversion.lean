import Mathlib

/-! # Proposition 3, its corollary on the threshold, and the derivative of the heat -/

open MeasureTheory Set Filter Topology

namespace Solar

variable {α : Type*} [MeasurableSpace α] {μ : Measure α}

/-- Bounded measurable functions: representatives of the elements of `L^∞`. -/
structure BM (m : α → ℝ) : Prop where
  meas : Measurable m
  bdd : ∃ K, ∀ x, |m x| ≤ K

lemma BM.const (c : ℝ) : BM (fun _ : α => c) := ⟨measurable_const, |c|, fun _ => le_rfl⟩

lemma BM.mul {m n : α → ℝ} (hm : BM m) (hn : BM n) : BM fun x => m x * n x := by
  obtain ⟨K, hK⟩ := hm.bdd
  obtain ⟨L, hL⟩ := hn.bdd
  refine ⟨hm.meas.mul hn.meas, K * L, fun x => ?_⟩
  rw [abs_mul]
  exact mul_le_mul (hK x) (hL x) (abs_nonneg _) ((abs_nonneg _).trans (hK x))

lemma BM.int {m f : α → ℝ} (hm : BM m) (hf : Integrable f μ) :
    Integrable (fun x => m x * f x) μ := by
  obtain ⟨K, hK⟩ := hm.bdd
  refine (hf.norm.const_mul K).mono' (hm.meas.aestronglyMeasurable.mul hf.1) ?_
  refine Eventually.of_forall fun x => ?_
  rw [norm_mul, Real.norm_eq_abs]
  exact mul_le_mul_of_nonneg_right (hK x) (norm_nonneg _)

/-- Integration against a bounded function, as a continuous functional on `L¹`. -/
theorem exists_pairing {m : α → ℝ} (hm : BM m) :
    ∃ T : Lp ℝ 1 μ →L[ℝ] ℝ, ∀ f : Lp ℝ 1 μ, T f = ∫ x, m x * f x ∂μ := by
  obtain ⟨K, hK⟩ := hm.bdd
  let T : Lp ℝ 1 μ →ₗ[ℝ] ℝ :=
    { toFun := fun f => ∫ x, m x * f x ∂μ
      map_add' := fun f g => by
        rw [← integral_add (hm.int (L1.integrable_coeFn f)) (hm.int (L1.integrable_coeFn g))]
        refine integral_congr_ae ?_
        filter_upwards [Lp.coeFn_add f g] with x h
        rw [h, Pi.add_apply]; ring
      map_smul' := fun c f => by
        rw [RingHom.id_apply, smul_eq_mul, ← integral_const_mul]
        refine integral_congr_ae ?_
        filter_upwards [Lp.coeFn_smul c f] with x h
        rw [h, Pi.smul_apply, smul_eq_mul]; ring }
  refine ⟨T.mkContinuous K fun f => ?_, fun f => rfl⟩
  calc ‖T f‖ ≤ ∫ x, ‖m x * f x‖ ∂μ := norm_integral_le_integral_norm _
    _ ≤ ∫ x, K * ‖f x‖ ∂μ := by
        refine integral_mono (hm.int (L1.integrable_coeFn f)).norm
          ((L1.integrable_coeFn f).norm.const_mul K) fun x => ?_
        simp only [norm_mul, Real.norm_eq_abs]
        exact mul_le_mul_of_nonneg_right (hK x) (abs_nonneg _)
    _ = K * ‖f‖ := by rw [integral_const_mul, L1.norm_eq_integral_norm]

/-- Temperature factor, with cell temperature `Ta + R G`. -/
noncomputable def phi (μ : Measure α) (β R Ta Tref : ℝ) (f : α → ℝ) : ℝ :=
  1 - β * (Ta + R * ∫ x, f x ∂μ - Tref)

/-- Electrical power, equation (2). -/
noncomputable def P (μ : Measure α) (s : α → ℝ) (η β R Ta Tref : ℝ) (f : α → ℝ) : ℝ :=
  η * (∫ x, s x * f x ∂μ) * phi μ β R Ta Tref f

/-- Marginal electricity, equation (3). -/
noncomputable def p (μ : Measure α) (s : α → ℝ) (η β R Ta Tref : ℝ) (f : α → ℝ) (x : α) : ℝ :=
  η * (s x * phi μ β R Ta Tref f - β * R * ∫ y, s y * f y ∂μ)

/-- **Proposition 3(a).** `P` is differentiable on `L¹`, and `p` is the density of its
derivative. -/
theorem marginal {s : α → ℝ} (hs : BM s) (η β R Ta Tref : ℝ) (E : Lp ℝ 1 μ) :
    ∃ T : Lp ℝ 1 μ →L[ℝ] ℝ, HasFDerivAt (fun f : Lp ℝ 1 μ => P μ s η β R Ta Tref f) T E ∧
      ∀ δ : Lp ℝ 1 μ, T δ = ∫ x, p μ s η β R Ta Tref E x * δ x ∂μ := by
  obtain ⟨J, hJ⟩ := exists_pairing (μ := μ) hs
  obtain ⟨G, hG⟩ := exists_pairing (μ := μ) (BM.const (α := α) 1)
  have hG' : ∀ f : Lp ℝ 1 μ, G f = ∫ x, f x ∂μ := fun f => by simp [hG]
  have h1 : HasFDerivAt (fun f : Lp ℝ 1 μ => η * J f) (η • J) E := J.hasFDerivAt.const_mul η
  have h2 : HasFDerivAt (fun f : Lp ℝ 1 μ => 1 - β * (Ta + R * G f - Tref))
      (-(β • (R • G))) E :=
    ((((G.hasFDerivAt.const_mul R).const_add Ta).sub_const Tref).const_mul β).const_sub 1
  refine ⟨_, (h1.mul h2).congr_of_eventuallyEq (Eventually.of_forall fun f => ?_), fun δ => ?_⟩
  · simp only [P, phi, Pi.mul_apply, hJ, hG']
  · have i1 := (hs.int (L1.integrable_coeFn δ)).const_mul (η * phi μ β R Ta Tref E)
    have i2 := (L1.integrable_coeFn δ).const_mul (η * (β * R * ∫ y, s y * E y ∂μ))
    have e : ∫ x, p μ s η β R Ta Tref E x * δ x ∂μ
        = η * phi μ β R Ta Tref E * J δ - η * (β * R * J E) * G δ := by
      rw [hJ, hJ, hG', ← integral_const_mul, ← integral_const_mul, ← integral_sub i1 i2]
      exact integral_congr_ae (Eventually.of_forall fun x => by simp only [p]; ring)
    rw [e]
    change η * J E * -(β * (R * G δ)) + (1 - β * (Ta + R * G E - Tref)) * (η * J δ) = _
    simp only [phi, ← hG']
    ring

/-- **Proposition 3(b).** Sign of the marginal electricity. -/
theorem marginal_neg_iff {s : α → ℝ} {η β R Ta Tref : ℝ} {f : α → ℝ} (hη : 0 < η)
    (hφ : 0 < phi μ β R Ta Tref f) (x : α) :
    p μ s η β R Ta Tref f x < 0 ↔
      s x < β * R * (∫ y, s y * f y ∂μ) / phi μ β R Ta Tref f := by
  rw [lt_div_iff₀ hφ, p, mul_neg_iff]
  constructor
  · rintro (⟨_, h⟩ | ⟨h, _⟩)
    · linarith
    · linarith
  · exact fun h => Or.inl ⟨hη, by linarith⟩

/-- **Proposition 3(b), second part.** No condition on the temperature factor is needed. -/
theorem marginal_neg_of_zero {s : α → ℝ} {η β R Ta Tref : ℝ} {f : α → ℝ} (hη : 0 < η)
    (hβ : 0 < β) (hR : 0 < R) (hJ : 0 < ∫ y, s y * f y ∂μ) {x : α} (hx : s x = 0) :
    p μ s η β R Ta Tref f x < 0 := by
  have : 0 < η * (β * R * ∫ y, s y * f y ∂μ) := by positivity
  rw [p, hx]; linarith

/-- **Proposition 3(c).** Exact gain when light `r` with `s r = 0` is removed. -/
theorem filter_gain {s : α → ℝ} (η β R Ta Tref : ℝ) {f r : α → ℝ}
    (hf : Integrable f μ) (hr : Integrable r μ) (h0 : ∀ᵐ x ∂μ, s x * r x = 0) :
    P μ s η β R Ta Tref (fun x => f x - r x)
      = P μ s η β R Ta Tref f + η * β * R * (∫ x, s x * f x ∂μ) * ∫ x, r x ∂μ := by
  have e1 : ∫ x, s x * (f x - r x) ∂μ = ∫ x, s x * f x ∂μ :=
    integral_congr_ae (by filter_upwards [h0] with x h; rw [mul_sub, h, sub_zero])
  simp only [P, phi, e1, integral_sub hf hr]; ring

/-- Mean of the marginal electricity over the hours, equation (4). -/
noncomputable def pbar {ι : Type*} [Fintype ι] (μ : Measure α) (s : α → ℝ) (η β Tref : ℝ)
    (R Ta : ι → ℝ) (E : ι → α → ℝ) (x : α) : ℝ :=
  (∑ h, E h x * p μ s η β (R h) (Ta h) Tref (E h) x) / ∑ h, E h x

/-- The mean is negative wherever the cell does not respond. -/
theorem pbar_neg {ι : Type*} [Fintype ι] [Nonempty ι] {s : α → ℝ} {η β Tref : ℝ}
    {R Ta : ι → ℝ} {E : ι → α → ℝ} (hη : 0 < η) (hβ : 0 < β) (hR : ∀ h, 0 < R h)
    (hJ : ∀ h, 0 < ∫ y, s y * E h y ∂μ) {x : α} (hE : ∀ h, 0 < E h x) (hx : s x = 0) :
    pbar μ s η β Tref R Ta E x < 0 :=
  div_neg_of_neg_of_pos
    (Finset.sum_neg (fun h _ => mul_neg_of_pos_of_neg (hE h)
      (marginal_neg_of_zero hη hβ (hR h) (hJ h) hx)) Finset.univ_nonempty)
    (Finset.sum_pos (fun h _ => hE h) Finset.univ_nonempty)

/-- **Corollary 1.** Existence and uniqueness of the threshold for a continuous function
that is non-negative somewhere and negative at the right end. -/
theorem threshold {a b : ℝ} {f : ℝ → ℝ} (hf : ContinuousOn f (Icc a b))
    (h0 : ∃ x ∈ Icc a b, 0 ≤ f x) (hb : f b < 0) :
    ∃! l, l ∈ Ico a b ∧ f l = 0 ∧ ∀ x ∈ Ioc l b, f x < 0 := by
  obtain ⟨x₀, hx₀, hfx⟩ := h0
  let K := Icc a b ∩ f ⁻¹' Ici 0
  have hK : IsCompact K :=
    isCompact_Icc.of_isClosed_subset (hf.preimage_isClosed_of_isClosed isClosed_Icc isClosed_Ici)
      inter_subset_left
  obtain ⟨l, hl⟩ := hK.exists_isGreatest ⟨x₀, hx₀, hfx⟩
  have hl0 : 0 ≤ f l := hl.1.2
  have hlb : l < b := lt_of_le_of_ne hl.1.1.2 fun h => by rw [h] at hl0; linarith
  have right : ∀ x ∈ Ioc l b, f x < 0 := fun x hx => by
    by_contra h
    exact absurd (hl.2 ⟨⟨hl.1.1.1.trans hx.1.le, hx.2⟩, not_lt.mp h⟩) (not_le.mpr hx.1)
  have zero : f l = 0 := by
    obtain ⟨y, hy, e⟩ := intermediate_value_Icc' hlb.le
      (hf.mono (Icc_subset_Icc_left hl.1.1.1)) ⟨hb.le, hl0⟩
    have : y ≤ l := hl.2 ⟨⟨hl.1.1.1.trans hy.1, hy.2⟩, e.ge⟩
    rw [← le_antisymm this hy.1, e]
  refine ⟨l, ⟨⟨hl.1.1.1, hlb⟩, zero, right⟩, fun y hy => ?_⟩
  obtain ⟨hy1, hy2, hy3⟩ := hy
  rcases lt_trichotomy y l with h | h | h
  · have := hy3 l ⟨h, hlb.le⟩; linarith
  · exact h
  · have := right y ⟨h, hy1.2.le⟩; linarith

/-- Useful heat, equation (5). -/
noncomputable def Q (μ : Measure α) (χ : α → ℝ) (F U Tm Ta : ℝ) (f : α → ℝ) : ℝ :=
  F * max (∫ x, χ x * f x ∂μ - U * (Tm - Ta)) 0

open Classical in
/-- Marginal heat, equation (6); the value at the threshold is irrelevant. -/
noncomputable def q (μ : Measure α) (χ : α → ℝ) (F U Tm Ta : ℝ) (f : α → ℝ) (x : α) : ℝ :=
  if U * (Tm - Ta) < ∫ y, χ y * f y ∂μ then F * χ x else 0

/-- **Lemma 1.** `Q` is differentiable off the threshold, and `q` is the density of its
derivative. -/
theorem heat_marginal {χ : α → ℝ} (hχ : BM χ) (F U Tm Ta : ℝ) (E : Lp ℝ 1 μ)
    (hE : ∫ x, χ x * E x ∂μ ≠ U * (Tm - Ta)) :
    ∃ T : Lp ℝ 1 μ →L[ℝ] ℝ, HasFDerivAt (fun f : Lp ℝ 1 μ => Q μ χ F U Tm Ta f) T E ∧
      ∀ δ : Lp ℝ 1 μ, T δ = ∫ x, q μ χ F U Tm Ta E x * δ x ∂μ := by
  obtain ⟨X, hX⟩ := exists_pairing (μ := μ) hχ
  rcases lt_or_gt_of_ne hE with h | h
  · refine ⟨0, (hasFDerivAt_const (0 : ℝ) E).congr_of_eventuallyEq ?_, fun δ => ?_⟩
    · have : ∀ᶠ f in 𝓝 E, X f < U * (Tm - Ta) :=
        X.continuous.continuousAt.eventually (gt_mem_nhds (by rw [hX]; exact h))
      filter_upwards [this] with f hf
      rw [hX] at hf
      simp [Q, max_eq_right (sub_nonpos.mpr hf.le)]
    · simp [q, not_lt.mpr h.le]
  · refine ⟨F • X, ((X.hasFDerivAt.sub_const (U * (Tm - Ta))).const_mul F).congr_of_eventuallyEq
      ?_, fun δ => ?_⟩
    · have : ∀ᶠ f in 𝓝 E, U * (Tm - Ta) < X f :=
        X.continuous.continuousAt.eventually (lt_mem_nhds (by rw [hX]; exact h))
      filter_upwards [this] with f hf
      rw [hX] at hf
      simp [Q, max_eq_left (sub_nonneg.mpr hf.le), hX]
    · change F * X δ = _
      simp only [q, ite_eq_left h, hX, ← integral_const_mul, mul_assoc]

end Solar
