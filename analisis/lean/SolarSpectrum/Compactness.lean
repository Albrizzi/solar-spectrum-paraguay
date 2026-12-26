import Mathlib

/-! # Existence of an optimal filter

A continuous function of finitely many integrals `∫ θ f_j` attains its maximum over the measurable
`θ` with values in `[0, 1]`. The proof is weak-* compactness (Banach–Alaoglu) in the dual of `L²`
together with the Riesz representation. -/

open MeasureTheory Set Filter Topology

namespace Solar

variable {α : Type*} [MeasurableSpace α]

/-- Admissible filters. -/
structure Filt (θ : α → ℝ) : Prop where
  meas : Measurable θ
  nonneg : ∀ x, 0 ≤ θ x
  le_one : ∀ x, θ x ≤ 1

lemma memLp_two {ν : Measure α} [IsFiniteMeasure ν] {f : α → ℝ} (hf : Measurable f) {K : ℝ}
    (hK : ∀ x, |f x| ≤ K) : MemLp f 2 ν :=
  MemLp.of_bound hf.aestronglyMeasurable K (Eventually.of_forall hK)

variable (ν : Measure α) [IsFiniteMeasure ν]

/-- Functionals on `L²` that behave like integration against a filter. -/
def KK : Set (WeakDual ℝ (Lp ℝ 2 ν)) :=
  {φ | ∀ g : Lp ℝ 2 ν, 0 ≤ g → 0 ≤ φ g ∧ φ g ≤ ∫ x, g x ∂ν}

lemma lp_integrable (g : Lp ℝ 2 ν) : Integrable g ν :=
  (Lp.memLp g).integrable (by norm_num)

omit [IsFiniteMeasure ν] in
lemma isClosed_KK : IsClosed (KK ν) := by
  have : KK ν = ⋂ (g : Lp ℝ 2 ν) (_ : 0 ≤ g),
      {φ : WeakDual ℝ (Lp ℝ 2 ν) | 0 ≤ φ g ∧ φ g ≤ ∫ x, g x ∂ν} := by
    ext φ; simp [KK]
  rw [this]
  refine isClosed_iInter fun g => isClosed_iInter fun _ => ?_
  exact (isClosed_le continuous_const (WeakDual.continuous_eval continuous_id g)).inter
    (isClosed_le (WeakDual.continuous_eval continuous_id g) continuous_const)

lemma integral_le_norm (g : Lp ℝ 2 ν) :
    ∫ x, g x ∂ν ≤ ‖indicatorConstLp 2 MeasurableSet.univ (measure_ne_top ν univ) (1 : ℝ)‖ * ‖g‖ := by
  have h := L2.inner_indicatorConstLp_one (𝕜 := ℝ) MeasurableSet.univ (measure_ne_top ν univ) g
  rw [Measure.restrict_univ] at h
  rw [← h]
  exact real_inner_le_norm _ _

lemma isCompact_KK : IsCompact (KK ν) := by
  set r := ‖indicatorConstLp 2 MeasurableSet.univ (measure_ne_top ν univ) (1 : ℝ)‖
  refine (WeakDual.isCompact_closedBall (𝕜 := ℝ) (0 : StrongDual ℝ (Lp ℝ 2 ν)) r).of_isClosed_subset
    (isClosed_KK ν) fun φ hφ => ?_
  rw [mem_preimage, mem_closedBall_zero_iff]
  refine ContinuousLinearMap.opNorm_le_bound _ (norm_nonneg _) fun g => ?_
  have h1 := hφ |g| (abs_nonneg g)
  have h2 := (hφ (|g| - g) (sub_nonneg.mpr (le_abs_self g))).1
  have h3 := (hφ (|g| + g) (by
    have := sub_nonneg.mpr (neg_le_abs g); rwa [sub_neg_eq_add] at this)).1
  rw [map_sub] at h2
  rw [map_add] at h3
  have h4 := integral_le_norm ν |g|
  rw [norm_abs_eq_norm] at h4
  change |φ g| ≤ r * ‖g‖
  exact abs_le.mpr ⟨by linarith [h1.2], by linarith [h1.2]⟩

/-- Every admissible filter gives an element of `KK`. -/
lemma filt_mem {θ : α → ℝ} (hθ : Filt θ) :
    ∃ φ ∈ KK ν, ∀ g : Lp ℝ 2 ν, φ g = ∫ x, θ x * g x ∂ν := by
  have hm : MemLp θ 2 ν := memLp_two hθ.meas (K := 1) fun x =>
    abs_le.mpr ⟨by linarith [hθ.nonneg x], hθ.le_one x⟩
  let φ : WeakDual ℝ (Lp ℝ 2 ν) :=
    StrongDual.toWeakDual (InnerProductSpace.toDual ℝ (Lp ℝ 2 ν) (hm.toLp θ))
  have e : ∀ g : Lp ℝ 2 ν, φ g = ∫ x, θ x * g x ∂ν := fun g => by
    change inner ℝ (hm.toLp θ) g = _
    rw [L2.inner_def]
    refine integral_congr_ae ?_
    filter_upwards [hm.coeFn_toLp] with x h
    rw [h]; simp [mul_comm]
  refine ⟨φ, fun g hg => ?_, e⟩
  have g0 : 0 ≤ᵐ[ν] g := (Lp.coeFn_nonneg g).mpr hg
  rw [e]
  refine ⟨integral_nonneg_of_ae ?_, integral_mono_of_nonneg ?_ (lp_integrable ν g) ?_⟩
  · filter_upwards [g0] with x h using mul_nonneg (hθ.nonneg x) h
  · filter_upwards [g0] with x h using mul_nonneg (hθ.nonneg x) h
  · filter_upwards [g0] with x h using mul_le_of_le_one_left h (hθ.le_one x)

/-- Every element of `KK` comes from an admissible filter. -/
lemma exists_filt {φ : WeakDual ℝ (Lp ℝ 2 ν)} (hφ : φ ∈ KK ν) :
    ∃ θ : α → ℝ, Filt θ ∧ ∀ g : Lp ℝ 2 ν, φ g = ∫ x, θ x * g x ∂ν := by
  let t : Lp ℝ 2 ν := (InnerProductSpace.toDual ℝ (Lp ℝ 2 ν)).symm (WeakDual.toStrongDual φ)
  have ht : ∀ g : Lp ℝ 2 ν, inner ℝ t g = φ g := fun g =>
    InnerProductSpace.toDual_symm_apply
  have hB : ∀ B, MeasurableSet B → 0 ≤ ∫ x in B, t x ∂ν ∧ ∫ x in B, t x ∂ν ≤ ∫ _ in B, (1 : ℝ) ∂ν := by
    intro B hB
    have hn := measure_ne_top ν B
    let g := indicatorConstLp 2 hB hn (1 : ℝ)
    have hg : 0 ≤ g := by
      rw [← Lp.coeFn_nonneg]
      filter_upwards [indicatorConstLp_coeFn (p := 2) (hs := hB) (hμs := hn) (c := (1 : ℝ))] with x h
      rw [h]; exact indicator_nonneg (fun _ _ => zero_le_one) x
    have h1 : φ g = ∫ x in B, t x ∂ν := by
      rw [← ht, real_inner_comm, L2.inner_indicatorConstLp_one hB hn]
    have h2 : ∫ x, g x ∂ν = ∫ _ in B, (1 : ℝ) ∂ν := by
      rw [integral_congr_ae (indicatorConstLp_coeFn (p := 2) (hs := hB) (hμs := hn) (c := (1 : ℝ))),
        integral_indicator hB]
    have := hφ g hg
    rwa [h1, h2] at this
  have ti := lp_integrable ν t
  have t0 : 0 ≤ᵐ[ν] t := ae_nonneg_of_forall_setIntegral_nonneg ti fun B m _ => (hB B m).1
  have t1 : t ≤ᵐ[ν] fun _ => (1 : ℝ) :=
    ae_le_of_forall_setIntegral_le ti (integrable_const 1) fun B m _ => (hB B m).2
  let t' := (Lp.aestronglyMeasurable t).mk t
  have mt : Measurable t' := (Lp.aestronglyMeasurable t).stronglyMeasurable_mk.measurable
  have et : t =ᵐ[ν] t' := (Lp.aestronglyMeasurable t).ae_eq_mk
  refine ⟨fun x => max 0 (min 1 (t' x)), ⟨measurable_const.max (measurable_const.min mt),
    fun x => le_max_left _ _, fun x => max_le zero_le_one (min_le_left _ _)⟩, fun g => ?_⟩
  rw [← ht, L2.inner_def]
  refine integral_congr_ae ?_
  filter_upwards [t0, t1, et] with x h0 h1 h
  have h0' : 0 ≤ t x := h0
  have h1' : t x ≤ 1 := h1
  rw [← h, min_eq_right h1', max_eq_right h0']
  simp [mul_comm]

/-- Attainment of the maximum for a finite measure and bounded functions. -/
theorem exists_max_filter {κ : Type*} {f : κ → α → ℝ} (hf : ∀ j, Measurable (f j))
    (hb : ∀ j, ∃ K, ∀ x, |f j x| ≤ K) {Φ : (κ → ℝ) → ℝ} (hΦ : Continuous Φ) :
    ∃ θ, Filt θ ∧ ∀ θ', Filt θ' →
      Φ (fun j => ∫ x, θ' x * f j x ∂ν) ≤ Φ (fun j => ∫ x, θ x * f j x ∂ν) := by
  have hm : ∀ j, MemLp (f j) 2 ν := fun j => by
    obtain ⟨K, hK⟩ := hb j
    exact memLp_two (hf j) hK
  let g : κ → Lp ℝ 2 ν := fun j => (hm j).toLp (f j)
  have eg : ∀ (θ : α → ℝ) j, ∫ x, θ x * g j x ∂ν = ∫ x, θ x * f j x ∂ν := fun θ j => by
    refine integral_congr_ae ?_
    filter_upwards [(hm j).coeFn_toLp] with x h; rw [h]
  have cont : Continuous fun φ : WeakDual ℝ (Lp ℝ 2 ν) => Φ fun j => φ (g j) :=
    hΦ.comp (continuous_pi fun j => WeakDual.continuous_eval continuous_id (g j))
  obtain ⟨φ₁, h₁, -⟩ := filt_mem ν (θ := fun _ => 0)
    ⟨measurable_const, fun _ => le_rfl, fun _ => zero_le_one⟩
  obtain ⟨φ, hφ, hmax⟩ := (isCompact_KK ν).exists_isMaxOn ⟨φ₁, h₁⟩ cont.continuousOn
  obtain ⟨θ, hθ, e⟩ := exists_filt ν hφ
  refine ⟨θ, hθ, fun θ' hθ' => ?_⟩
  obtain ⟨φ', hφ', e'⟩ := filt_mem ν hθ'
  have := hmax hφ'
  simpa only [mem_ofPred_eq, e, e', eg] using this

end Solar
