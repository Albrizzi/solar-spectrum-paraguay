import Mathlib

/-! # Proposition 2: the correction of least relative entropy -/

open MeasureTheory Set Filter

namespace Solar

variable {α : Type*} [MeasurableSpace α] {μ : Measure α}

/-- `u log (u / e) ≥ u - e`, with equality only if `u = e`. -/
lemma entropy_ge {u e : ℝ} (hu : 0 ≤ u) (he : 0 < e) : u - e ≤ u * Real.log (u / e) := by
  rcases hu.eq_or_lt with rfl | hu
  · simp [he.le]
  · have h := Real.one_sub_inv_le_log_of_pos (div_pos hu he)
    have := mul_le_mul_of_nonneg_left h hu.le
    have e1 : u * (1 - (u / e)⁻¹) = u - e := by field_simp
    linarith

lemma entropy_eq {u e : ℝ} (hu : 0 ≤ u) (he : 0 < e) (h : u * Real.log (u / e) = u - e) :
    u = e := by
  rcases hu.eq_or_lt with rfl | hu
  · simp at h; linarith
  · by_contra hne
    have hx : (u / e)⁻¹ ≠ 1 := by
      intro h1; rw [inv_eq_one, div_eq_one_iff_eq he.ne'] at h1; exact hne h1
    have h1 := Real.log_lt_sub_one_of_pos (inv_pos.mpr (div_pos hu he)) hx
    rw [Real.log_inv] at h1
    have h2 := mul_lt_mul_of_pos_left h1 hu
    have e1 : u * ((u / e)⁻¹ - 1) = e - u := by field_simp
    rw [e1] at h2
    linarith

open Classical in
/-- Relative entropy `∫ Z log (Z / E)`, equal to `+∞` if the integrand is not integrable.
This is the usual value, because the negative part is integrable (`negPart_integrable`). -/
noncomputable def relEnt (μ : Measure α) (Z E : α → ℝ) : EReal :=
  if Integrable (fun x => Z x * Real.log (Z x / E x)) μ
  then ((∫ x, Z x * Real.log (Z x / E x) ∂μ : ℝ) : EReal) else ⊤

/-- The negative part of the integrand is always integrable. -/
lemma negPart_integrable {Z E : α → ℝ} (hE : Integrable E μ) (hE0 : ∀ᵐ x ∂μ, 0 < E x)
    (hZ : Integrable Z μ) (hZ0 : 0 ≤ᵐ[μ] Z) :
    Integrable (fun x => max (-(Z x * Real.log (Z x / E x))) 0) μ := by
  refine hE.mono' ?_ ?_
  · have := (hZ.1.aemeasurable.mul
      (Real.measurable_log.comp_aemeasurable (hZ.1.aemeasurable.div hE.1.aemeasurable))).neg
    exact (this.max aemeasurable_const).aestronglyMeasurable
  · filter_upwards [hE0, hZ0] with x h1 h2
    have := entropy_ge h2 h1
    simp only [Pi.zero_apply] at h2
    rw [Real.norm_of_nonneg (le_max_right _ _)]
    exact max_le (by linarith) h1.le

/-- Admissible spectra: the energies in `A` and outside `A` are prescribed. -/
structure Admissible (μ : Measure α) (A : Set α) (a₁ a₂ : ℝ) (Z : α → ℝ) : Prop where
  int : Integrable Z μ
  nonneg : 0 ≤ᵐ[μ] Z
  in1 : ∫ x in A, Z x ∂μ = a₁
  in2 : ∫ x in Aᶜ, Z x ∂μ = a₂

open Classical in
/-- The corrected spectrum. -/
noncomputable def Ehat (μ : Measure α) (A : Set α) (a₁ a₂ : ℝ) (E : α → ℝ) (x : α) : ℝ :=
  (if x ∈ A then a₁ / ∫ y in A, E y ∂μ else a₂ / ∫ y in Aᶜ, E y ∂μ) * E x

lemma setInt_pos {E : α → ℝ} {B : Set α} (hE : Integrable E μ)
    (hE0 : ∀ᵐ x ∂μ, 0 < E x) (hB : μ B ≠ 0) : 0 < ∫ x in B, E x ∂μ := by
  have h0 : ∀ᵐ x ∂(μ.restrict B), 0 < E x := ae_restrict_of_ae hE0
  rw [integral_pos_iff_support_of_nonneg_ae (h0.mono fun x h => h.le) hE.integrableOn]
  have : (μ.restrict B) (Function.support E)ᶜ = 0 := by
    refine measure_mono_null ?_ h0
    intro x hx; simp only [Function.mem_support, mem_compl_iff, not_not] at hx
    simp [hx]
  rw [pos_iff_ne_zero]
  intro h
  have h2 : (μ.restrict B) univ = 0 := by
    rw [← union_compl_self (Function.support E)]; exact measure_union_null h this
  rw [Measure.restrict_apply_univ] at h2
  exact hB h2

/-- **Proposition 2.** -/
theorem projection {E : α → ℝ} {A : Set α} {a₁ a₂ : ℝ} (hE : Integrable E μ)
    (hE0 : ∀ᵐ x ∂μ, 0 < E x) (hA : MeasurableSet A) (h1 : μ A ≠ 0) (h2 : μ Aᶜ ≠ 0)
    (ha₁ : 0 < a₁) (ha₂ : 0 < a₂) :
    Admissible μ A a₁ a₂ (Ehat μ A a₁ a₂ E) ∧ relEnt μ (Ehat μ A a₁ a₂ E) E < ⊤ ∧
      ∀ Z, Admissible μ A a₁ a₂ Z →
        relEnt μ (Ehat μ A a₁ a₂ E) E ≤ relEnt μ Z E ∧
        (relEnt μ Z E = relEnt μ (Ehat μ A a₁ a₂ E) E → Z =ᵐ[μ] Ehat μ A a₁ a₂ E) := by
  classical
  have m1 := setInt_pos hE hE0 h1
  have m2 := setInt_pos hE hE0 h2
  set c₁ := a₁ / ∫ y in A, E y ∂μ with hc₁
  set c₂ := a₂ / ∫ y in Aᶜ, E y ∂μ with hc₂
  have p1 : 0 < c₁ := div_pos ha₁ m1
  have p2 : 0 < c₂ := div_pos ha₂ m2
  set H := Ehat μ A a₁ a₂ E with hH
  have H1 : ∀ x ∈ A, H x = c₁ * E x := fun x hx => by simp [hH, Ehat, hx, hc₁]
  have H2 : ∀ x ∈ Aᶜ, H x = c₂ * E x := fun x hx => by
    have : x ∉ A := hx
    simp [hH, Ehat, this, hc₂]
  have i1 : IntegrableOn H A μ :=
    (show IntegrableOn (fun x => c₁ * E x) A μ from hE.integrableOn.const_mul c₁).congr_fun (fun x hx => (H1 x hx).symm) hA
  have i2 : IntegrableOn H Aᶜ μ :=
    (show IntegrableOn (fun x => c₂ * E x) Aᶜ μ from hE.integrableOn.const_mul c₂).congr_fun (fun x hx => (H2 x hx).symm) hA.compl
  have iH : Integrable H μ := by
    rw [← integrableOn_univ, ← union_compl_self A]; exact i1.union i2
  have Hpos : ∀ᵐ x ∂μ, 0 < H x := by
    filter_upwards [hE0] with x hx
    by_cases hxA : x ∈ A
    · rw [H1 x hxA]; positivity
    · rw [H2 x hxA]; positivity
  have adm : Admissible μ A a₁ a₂ H := by
    refine ⟨iH, Hpos.mono fun x h => h.le, ?_, ?_⟩
    · rw [setIntegral_congr_fun hA H1, integral_const_mul, hc₁, div_mul_cancel₀ _ m1.ne']
    · rw [setIntegral_congr_fun hA.compl H2, integral_const_mul, hc₂, div_mul_cancel₀ _ m2.ne']
  -- the function `L = log (H / E)` is constant on each band
  let L : α → ℝ := fun x => if x ∈ A then Real.log c₁ else Real.log c₂
  have L1 : ∀ x ∈ A, L x = Real.log c₁ := fun x hx => by simp [L, hx]
  have L2 : ∀ x ∈ Aᶜ, L x = Real.log c₂ := fun x hx => by
    have : x ∉ A := hx
    simp [L, this]
  have ZL : ∀ Z, Admissible μ A a₁ a₂ Z → Integrable (fun x => Z x * L x) μ ∧
      ∫ x, Z x * L x ∂μ = a₁ * Real.log c₁ + a₂ * Real.log c₂ := by
    intro Z hZ
    have j1 : IntegrableOn (fun x => Z x * L x) A μ :=
      (show IntegrableOn (fun x => Z x * Real.log c₁) A μ from
        hZ.int.integrableOn.mul_const _).congr_fun
        (fun x hx => by simp only [L1 x hx]) hA
    have j2 : IntegrableOn (fun x => Z x * L x) Aᶜ μ :=
      (show IntegrableOn (fun x => Z x * Real.log c₂) Aᶜ μ from
        hZ.int.integrableOn.mul_const _).congr_fun
        (fun x hx => by simp only [L2 x hx]) hA.compl
    have j : Integrable (fun x => Z x * L x) μ := by
      rw [← integrableOn_univ, ← union_compl_self A]; exact j1.union j2
    refine ⟨j, ?_⟩
    rw [← integral_add_compl hA j,
      setIntegral_congr_fun hA (g := fun x => Z x * Real.log c₁)
        (fun x hx => by simp only [L1 x hx]),
      setIntegral_congr_fun hA.compl (g := fun x => Z x * Real.log c₂)
        (fun x hx => by simp only [L2 x hx]),
      integral_mul_const, integral_mul_const, hZ.in1, hZ.in2]
  have tot : ∀ Z, Admissible μ A a₁ a₂ Z → ∫ x, Z x ∂μ = a₁ + a₂ := fun Z hZ => by
    rw [← integral_add_compl hA hZ.int, hZ.in1, hZ.in2]
  have LHE : ∀ᵐ x ∂μ, Real.log (H x / E x) = L x := by
    filter_upwards [hE0] with x hx
    by_cases hxA : x ∈ A
    · rw [H1 x hxA, L1 x hxA, mul_div_cancel_right₀ _ hx.ne']
    · rw [H2 x hxA, L2 x hxA, mul_div_cancel_right₀ _ hx.ne']
  have split : ∀ Z, 0 ≤ᵐ[μ] Z → ∀ᵐ x ∂μ,
      Z x * Real.log (Z x / E x) = Z x * Real.log (Z x / H x) + Z x * L x := by
    intro Z hZ
    filter_upwards [hE0, Hpos, LHE, hZ] with x e h l z
    rcases (show 0 ≤ Z x from z).eq_or_lt with z0 | z0
    · simp [← z0]
    · rw [← l, ← mul_add, ← Real.log_mul (by positivity) (by positivity)]
      congr 2; field_simp
  have entH : Integrable (fun x => H x * Real.log (H x / E x)) μ ∧
      ∫ x, H x * Real.log (H x / E x) ∂μ = a₁ * Real.log c₁ + a₂ * Real.log c₂ := by
    have e : (fun x => H x * L x) =ᵐ[μ] fun x => H x * Real.log (H x / E x) := by
      filter_upwards [LHE] with x h; rw [h]
    exact ⟨(ZL H adm).1.congr e, by rw [← integral_congr_ae e]; exact (ZL H adm).2⟩
  have rH : relEnt μ H E = ((a₁ * Real.log c₁ + a₂ * Real.log c₂ : ℝ) : EReal) := by
    rw [relEnt, ite_eq_left entH.1, entH.2]
  refine ⟨adm, by rw [rH]; exact EReal.coe_lt_top _, fun Z hZ => ?_⟩
  by_cases hi : Integrable (fun x => Z x * Real.log (Z x / E x)) μ
  · -- gap `Z log (Z / H) - (Z - H) ≥ 0`
    let D : α → ℝ := fun x => Z x * Real.log (Z x / E x) - Z x * L x - (Z x - H x)
    have Dint : Integrable D μ := (hi.sub (ZL Z hZ).1).sub (hZ.int.sub iH)
    have De : ∀ᵐ x ∂μ, D x = Z x * Real.log (Z x / H x) - (Z x - H x) := by
      filter_upwards [split Z hZ.nonneg] with x h; simp only [D]; rw [h]; ring
    have D0 : 0 ≤ᵐ[μ] D := by
      filter_upwards [De, Hpos, hZ.nonneg] with x d h z
      rw [d]; exact sub_nonneg.mpr (entropy_ge z h)
    have Dv : ∫ x, D x ∂μ
        = ∫ x, Z x * Real.log (Z x / E x) ∂μ - (a₁ * Real.log c₁ + a₂ * Real.log c₂) := by
      have a1 := integral_sub (f := fun x => Z x * Real.log (Z x / E x) - Z x * L x)
        (g := fun x => Z x - H x) (hi.sub (ZL Z hZ).1) (hZ.int.sub iH)
      simp only [D]
      rw [a1, integral_sub hi (ZL Z hZ).1, integral_sub hZ.int iH, (ZL Z hZ).2, tot Z hZ, tot H adm]
      ring
    have rZ : relEnt μ Z E = ((∫ x, Z x * Real.log (Z x / E x) ∂μ : ℝ) : EReal) := by
      rw [relEnt, ite_eq_left hi]
    rw [rZ, rH]
    refine ⟨EReal.coe_le_coe_iff.mpr (by have := integral_nonneg_of_ae D0; linarith), fun h => ?_⟩
    have h' := EReal.coe_eq_coe_iff.mp h
    have z := (integral_eq_zero_iff_of_nonneg_ae D0 Dint).mp (by rw [Dv, h', sub_self])
    filter_upwards [z, De, Hpos, hZ.nonneg] with x zx d hx zz
    rw [d] at zx
    exact entropy_eq zz hx (sub_eq_zero.mp zx)
  · have rZ : relEnt μ Z E = ⊤ := by rw [relEnt, ite_eq_right hi]
    rw [rZ, rH]
    exact ⟨le_top, fun h => absurd h.symm (EReal.coe_ne_top _)⟩

end Solar
