import Mathlib

/-! # Proposition 1: the cloud transmittance and its energy-weighted mean -/

open MeasureTheory Set Filter Topology

namespace Solar

/-- Two-stream coefficients. -/
noncomputable def gam1 (ω g : ℝ) : ℝ := 2 - ω * (1 + g)
noncomputable def gam2 (ω g : ℝ) : ℝ := ω * (1 - g)
noncomputable def kap (ω g : ℝ) : ℝ := Real.sqrt (gam1 ω g ^ 2 - gam2 ω g ^ 2)

/-- `sinh (k τ) / k`, read as `τ` if `k = 0`. -/
noncomputable def shc (k τ : ℝ) : ℝ := if k = 0 then τ else Real.sinh (k * τ) / k

/-- Reciprocal of the transmittance. -/
noncomputable def den (ω ρ g τ : ℝ) : ℝ :=
  Real.cosh (kap ω g * τ) + (gam1 ω g - ρ * gam2 ω g) * shc (kap ω g) τ

/-- Transmittance of the cloud, equation (1). -/
noncomputable def C (ω ρ g τ : ℝ) : ℝ := (den ω ρ g τ)⁻¹

lemma coef_pos {ω ρ g : ℝ} (hω : 0 ≤ ω) (hω1 : ω ≤ 1) (hg1 : g < 1) (hρ1 : ρ < 1) :
    0 < gam1 ω g - ρ * gam2 ω g := by
  unfold gam1 gam2
  have e : 2 - ω * (1 + g) - ρ * (ω * (1 - g)) = 2 * (1 - ω) + ω * ((1 - g) * (1 - ρ)) := by ring
  have h := mul_pos (sub_pos.mpr hg1) (sub_pos.mpr hρ1)
  rw [e]
  rcases hω.eq_or_lt with h0 | h0
  · rw [← h0]; norm_num
  · have := mul_pos h0 h; linarith

lemma kap_nonneg (ω g : ℝ) : 0 ≤ kap ω g := Real.sqrt_nonneg _

lemma shc_zero (k : ℝ) : shc k 0 = 0 := by unfold shc; split_ifs <;> simp

lemma shc_strictMono {k : ℝ} (hk : 0 ≤ k) : StrictMono (shc k) := by
  intro x y hxy
  unfold shc
  split_ifs with h
  · exact hxy
  · have hk' : 0 < k := lt_of_le_of_ne hk (Ne.symm h)
    exact div_lt_div_of_pos_right (Real.sinh_lt_sinh.mpr (mul_lt_mul_of_pos_left hxy hk')) hk'

lemma le_shc {k τ : ℝ} (hk : 0 ≤ k) (hτ : 0 ≤ τ) : τ ≤ shc k τ := by
  unfold shc
  split_ifs with h
  · exact le_rfl
  · have hk' : 0 < k := lt_of_le_of_ne hk (Ne.symm h)
    rw [le_div_iff₀ hk', mul_comm]
    exact Real.self_le_sinh_iff.mpr (by positivity)

lemma continuous_shc (k : ℝ) : Continuous (shc k) := by
  unfold shc
  split_ifs
  · exact continuous_id
  · exact (Real.continuous_sinh.comp (continuous_const.mul continuous_id)).div_const _

lemma den_zero (ω ρ g : ℝ) : den ω ρ g 0 = 1 := by simp [den, shc_zero]

section pointwise
variable {ω ρ g : ℝ} (hω : 0 ≤ ω) (hω1 : ω ≤ 1) (hg1 : g < 1) (hρ1 : ρ < 1)
include hω hω1 hg1 hρ1

lemma den_strictMonoOn : StrictMonoOn (den ω ρ g) (Ici 0) := by
  intro x hx y hy hxy
  have h0 : (0 : ℝ) ≤ x := hx
  have hk := kap_nonneg ω g
  have h1 : Real.cosh (kap ω g * x) ≤ Real.cosh (kap ω g * y) := by
    rw [Real.cosh_le_cosh, abs_of_nonneg (by positivity),
      abs_of_nonneg (mul_nonneg hk (h0.trans hxy.le))]
    exact mul_le_mul_of_nonneg_left hxy.le hk
  have h2 := mul_lt_mul_of_pos_left (shc_strictMono hk hxy) (coef_pos hω hω1 hg1 hρ1)
  unfold den; linarith

lemma one_le_den {τ : ℝ} (hτ : 0 ≤ τ) : 1 ≤ den ω ρ g τ := by
  rw [← den_zero ω ρ g]
  exact (den_strictMonoOn hω hω1 hg1 hρ1).monotoneOn (mem_Ici.mpr le_rfl) hτ hτ

lemma C_nonneg {τ : ℝ} (hτ : 0 ≤ τ) : 0 ≤ C ω ρ g τ :=
  inv_nonneg.mpr (zero_le_one.trans (one_le_den hω hω1 hg1 hρ1 hτ))

lemma C_le_one {τ : ℝ} (hτ : 0 ≤ τ) : C ω ρ g τ ≤ 1 :=
  inv_le_one_of_one_le₀ (one_le_den hω hω1 hg1 hρ1 hτ)

lemma C_strictAnti {x y : ℝ} (hx : 0 ≤ x) (hxy : x < y) : C ω ρ g y < C ω ρ g x :=
  inv_strictAnti₀ (zero_lt_one.trans_le (one_le_den hω hω1 hg1 hρ1 hx))
    (den_strictMonoOn hω hω1 hg1 hρ1 hx (hx.trans hxy.le) hxy)

lemma C_continuousOn : ContinuousOn (C ω ρ g) (Ici 0) := by
  refine ContinuousOn.inv₀ ?_ fun τ hτ => (zero_lt_one.trans_le (one_le_den hω hω1 hg1 hρ1 hτ)).ne'
  exact ((Real.continuous_cosh.comp (continuous_const.mul continuous_id)).add
    (continuous_const.mul (continuous_shc _))).continuousOn

lemma C_tendsto : Tendsto (C ω ρ g) atTop (𝓝 0) := by
  have ha := coef_pos hω hω1 hg1 hρ1
  have h : Tendsto (den ω ρ g) atTop atTop := by
    refine tendsto_atTop_mono' atTop ?_ (tendsto_id.const_mul_atTop ha)
    filter_upwards [eventually_ge_atTop 0] with τ hτ
    have := mul_le_mul_of_nonneg_left (le_shc (kap_nonneg ω g) hτ) ha.le
    have := Real.cosh_pos (kap ω g * τ)
    unfold den; simp only [id]; linarith
  exact h.inv_tendsto_atTop

end pointwise

variable {α : Type*} [MeasurableSpace α] {μ : Measure α}

lemma measurable_C {ω ρ : α → ℝ} (hω : Measurable ω) (hρ : Measurable ρ) (g τ : ℝ) :
    Measurable fun x => C (ω x) (ρ x) g τ := by
  have h1 : Measurable fun x => gam1 (ω x) g := by unfold gam1; fun_prop
  have h2 : Measurable fun x => gam2 (ω x) g := by unfold gam2; fun_prop
  have hk : Measurable fun x => kap (ω x) g := by unfold kap; fun_prop
  have hs : Measurable fun x => shc (kap (ω x) g) τ := by
    unfold shc
    exact Measurable.ite (hk (measurableSet_singleton 0)) measurable_const (by fun_prop)
  unfold C den
  fun_prop

/-- Energy-weighted mean of the transmittance. -/
noncomputable def Cbar (μ : Measure α) (ω ρ E : α → ℝ) (g τ : ℝ) : ℝ :=
  (∫ x, E x ∂μ)⁻¹ * ∫ x, C (ω x) (ρ x) g τ * E x ∂μ

/-- **Proposition 1.** -/
theorem cloud {ω ρ E : α → ℝ} {g : ℝ} (hωm : Measurable ω) (hρm : Measurable ρ)
    (hω : ∀ x, 0 ≤ ω x ∧ ω x ≤ 1) (hρ : ∀ x, 0 ≤ ρ x ∧ ρ x < 1) (hg : 0 ≤ g ∧ g < 1)
    (hE : Integrable E μ) (hE0 : 0 ≤ᵐ[μ] E) (hG : 0 < ∫ x, E x ∂μ) :
    ContinuousOn (Cbar μ ω ρ E g) (Ici 0) ∧ StrictAntiOn (Cbar μ ω ρ E g) (Ici 0) ∧
      Cbar μ ω ρ E g 0 = 1 ∧ Tendsto (Cbar μ ω ρ E g) atTop (𝓝 0) ∧
      ∀ t ∈ Ioc (0 : ℝ) 1, ∃! τ, 0 ≤ τ ∧ Cbar μ ω ρ E g τ = t := by
  have m : ∀ τ, AEStronglyMeasurable (fun x => C (ω x) (ρ x) g τ * E x) μ := fun τ =>
    (measurable_C hωm hρm g τ).aestronglyMeasurable.mul hE.1
  have bd : ∀ τ, 0 ≤ τ → ∀ᵐ x ∂μ, ‖C (ω x) (ρ x) g τ * E x‖ ≤ ‖E x‖ := fun τ hτ =>
    Eventually.of_forall fun x => by
      rw [norm_mul, Real.norm_of_nonneg (C_nonneg (hω x).1 (hω x).2 hg.2 (hρ x).2 hτ)]
      exact mul_le_of_le_one_left (norm_nonneg _) (C_le_one (hω x).1 (hω x).2 hg.2 (hρ x).2 hτ)
  have int : ∀ τ, 0 ≤ τ → Integrable (fun x => C (ω x) (ρ x) g τ * E x) μ := fun τ hτ =>
    hE.mono (m τ) (bd τ hτ)
  have c1 : ContinuousOn (Cbar μ ω ρ E g) (Ici 0) := by
    refine continuousOn_const.mul ?_
    refine continuousOn_of_dominated (bound := fun x => ‖E x‖) (fun τ _ => m τ) bd hE.norm ?_
    exact Eventually.of_forall fun x =>
      (C_continuousOn (hω x).1 (hω x).2 hg.2 (hρ x).2).mul continuousOn_const
  have c2 : StrictAntiOn (Cbar μ ω ρ E g) (Ici 0) := by
    intro x hx y hy hxy
    refine mul_lt_mul_of_pos_left ?_ (inv_pos.mpr hG)
    rw [← sub_pos, ← integral_sub (int x hx) (int y hy)]
    have e : ∀ z, C (ω z) (ρ z) g x * E z - C (ω z) (ρ z) g y * E z
        = (C (ω z) (ρ z) g x - C (ω z) (ρ z) g y) * E z := fun z => by ring
    have d : ∀ z, 0 < C (ω z) (ρ z) g x - C (ω z) (ρ z) g y := fun z =>
      sub_pos.mpr (C_strictAnti (hω z).1 (hω z).2 hg.2 (hρ z).2 hx hxy)
    refine (integral_pos_iff_support_of_nonneg_ae
      (f := fun z => C (ω z) (ρ z) g x * E z - C (ω z) (ρ z) g y * E z)
      ?_ ((int x hx).sub (int y hy))).mpr ?_
    rotate_left
    · rw [integral_pos_iff_support_of_nonneg_ae hE0 hE] at hG
      convert hG using 2
      ext z
      simp only [Function.mem_support, e, ne_eq, mul_eq_zero, (d z).ne', false_or]
    · filter_upwards [hE0] with z hz
      simp only [Pi.zero_apply, e]
      exact mul_nonneg (d z).le hz
  have c3 : Cbar μ ω ρ E g 0 = 1 := by
    simp only [Cbar, C, den_zero, inv_one, one_mul]
    exact inv_mul_cancel₀ hG.ne'
  have c4 : Tendsto (Cbar μ ω ρ E g) atTop (𝓝 0) := by
    have : Tendsto (fun τ => ∫ x, C (ω x) (ρ x) g τ * E x ∂μ) atTop (𝓝 (∫ _, (0 : ℝ) ∂μ)) := by
      refine tendsto_integral_filter_of_dominated_convergence (fun x => ‖E x‖)
        (Eventually.of_forall m) ?_ hE.norm ?_
      · filter_upwards [eventually_ge_atTop 0] with τ hτ using bd τ hτ
      · exact Eventually.of_forall fun x => by
          simpa using (C_tendsto (hω x).1 (hω x).2 hg.2 (hρ x).2).mul_const (E x)
    have h := this.const_mul (∫ x, E x ∂μ)⁻¹
    rw [integral_zero, mul_zero] at h
    exact h
  refine ⟨c1, c2, c3, c4, fun t ht => ?_⟩
  obtain ⟨T, hT0, hT⟩ : ∃ T, 0 ≤ T ∧ Cbar μ ω ρ E g T < t :=
    ((eventually_ge_atTop 0).and (c4.eventually (gt_mem_nhds ht.1))).exists
  obtain ⟨τ, hτ, e⟩ := intermediate_value_Icc' hT0 (c1.mono Icc_subset_Ici_self)
    ⟨hT.le, by rw [c3]; exact ht.2⟩
  exact ⟨τ, ⟨hτ.1, e⟩, fun y hy => c2.injOn hy.1 hτ.1 (hy.2.trans e.symm)⟩

end Solar
