import Mathlib
import SolarSpectrum.Conversion
import SolarSpectrum.Compactness

/-! # Proposition 4 and its corollary: division of the spectrum -/

open MeasureTheory Set Filter Topology

namespace Solar

variable {α : Type*} [MeasurableSpace α] {μ : Measure α} {ι : Type*} [Fintype ι]

/-- Data of the problem: optics, constants, and temperature, wind and spectrum of each hour. -/
structure Data (α ι : Type*) where
  (s χ : α → ℝ)
  (η β F U Tm Tref : ℝ)
  (R Ta : ι → ℝ)
  (E : ι → α → ℝ)

/-- Hypotheses on the data. -/
structure Data.Ok (d : Data α ι) (μ : Measure α) : Prop where
  s : BM d.s
  χ : BM d.χ
  χ0 : ∀ x, 0 ≤ d.χ x
  F0 : 0 ≤ d.F
  Em : ∀ h, Measurable (d.E h)
  Ei : ∀ h, Integrable (d.E h) μ
  E0 : ∀ h x, 0 ≤ d.E h x

/-- Electricity, heat and total value of a filter. -/
noncomputable def calP (μ : Measure α) (d : Data α ι) (θ : α → ℝ) : ℝ :=
  ∑ h, P μ d.s d.η d.β (d.R h) (d.Ta h) d.Tref (fun x => θ x * d.E h x)
noncomputable def calQ (μ : Measure α) (d : Data α ι) (θ : α → ℝ) : ℝ :=
  ∑ h, Q μ d.χ d.F d.U d.Tm (d.Ta h) (fun x => (1 - θ x) * d.E h x)
noncomputable def calW (μ : Measure α) (d : Data α ι) (w : ℝ) (θ : α → ℝ) : ℝ :=
  calP μ d θ + w * calQ μ d θ

/-- `θ` maximises the total value over the admissible filters. -/
def IsOpt (μ : Measure α) (d : Data α ι) (w : ℝ) (θ : α → ℝ) : Prop :=
  Filt θ ∧ ∀ θ', Filt θ' → calW μ d w θ' ≤ calW μ d w θ

/-- Advantage of the cell over the collector at the filter `θ`. -/
noncomputable def adv (μ : Measure α) (d : Data α ι) (w : ℝ) (θ : α → ℝ) (x : α) : ℝ :=
  ∑ h, d.E h x * (p μ d.s d.η d.β (d.R h) (d.Ta h) d.Tref (fun y => θ y * d.E h y) x
    - w * q μ d.χ d.F d.U d.Tm (d.Ta h) (fun y => (1 - θ y) * d.E h y) x)

lemma Filt.bm {θ : α → ℝ} (h : Filt θ) : BM θ :=
  ⟨h.meas, 1, fun x => abs_le.mpr ⟨by linarith [h.nonneg x], h.le_one x⟩⟩

/-! ### Existence -/

/-- **Proposition 4(a).** An optimal filter exists, for every `w`. -/
theorem exists_opt {d : Data α ι} (ok : d.Ok μ) (w : ℝ) : ∃ θ, IsOpt μ d w θ := by
  classical
  let T : α → ℝ := fun x => ∑ h, d.E h x
  have Tm : Measurable T := Finset.measurable_sum _ fun h _ => ok.Em h
  have T0 : ∀ x, 0 ≤ T x := fun x => Finset.sum_nonneg fun h _ => ok.E0 h x
  have Ti : Integrable T μ := integrable_finsetSum _ fun h _ => ok.Ei h
  have ET : ∀ h x, d.E h x ≤ T x := fun h x =>
    Finset.single_le_sum (f := fun h => d.E h x) (fun k _ => ok.E0 k x) (Finset.mem_univ h)
  let ν := μ.withDensity fun x => ((T x).toNNReal : ENNReal)
  have νf : IsFiniteMeasure ν := isFiniteMeasure_withDensity_ofReal Ti.2
  let e : ι → α → ℝ := fun h x => d.E h x / T x
  have em : ∀ h, Measurable (e h) := fun h => (ok.Em h).div Tm
  have eb : ∀ h x, |e h x| ≤ 1 := fun h x => by
    rw [abs_of_nonneg (div_nonneg (ok.E0 h x) (T0 x))]
    exact div_le_one_of_le₀ (ET h x) (T0 x)
  have ebm : ∀ h, BM (e h) := fun h => ⟨em h, 1, eb h⟩
  have eT : ∀ h x, T x * e h x = d.E h x := fun h x => by
    rcases (T0 x).eq_or_lt with h0 | h0
    · have := le_antisymm ((ET h x).trans h0.ge) (ok.E0 h x)
      rw [← h0, this, zero_mul]
    · exact mul_div_cancel₀ _ h0.ne'
  have conv : ∀ (m θ : α → ℝ) h,
      ∫ x, θ x * (m x * e h x) ∂ν = ∫ x, m x * (θ x * d.E h x) ∂μ := fun m θ h => by
    rw [integral_withDensity_eq_integral_smul Tm.real_toNNReal]
    refine integral_congr_ae (Eventually.of_forall fun x => ?_)
    simp only [NNReal.smul_def, smul_eq_mul, Real.coe_toNNReal _ (T0 x)]
    rw [← eT h x]; ring
  let m : Fin 3 → α → ℝ := ![d.s, fun _ => 1, d.χ]
  have mb : ∀ i, BM (m i) := fun i => by
    fin_cases i
    · exact ok.s
    · exact BM.const 1
    · exact ok.χ
  let Φ : (ι × Fin 3 → ℝ) → ℝ := fun v =>
    ∑ h, d.η * v (h, 0) * (1 - d.β * (d.Ta h + d.R h * v (h, 1) - d.Tref))
      + w * ∑ h, d.F * max ((∫ x, d.χ x * d.E h x ∂μ) - v (h, 2) - d.U * (d.Tm - d.Ta h)) 0
  have Φc : Continuous Φ := by fun_prop
  obtain ⟨θ, hθ, hmax⟩ := exists_max_filter ν (f := fun (j : ι × Fin 3) x => m j.2 x * e j.1 x)
    (fun j => (mb j.2).meas.mul (em j.1)) (fun j => ((mb j.2).mul (ebm j.1)).bdd) Φc
  have key : ∀ θ, Filt θ →
      Φ (fun j => ∫ x, θ x * (m j.2 x * e j.1 x) ∂ν) = calW μ d w θ := fun θ hθ => by
    have a : ∀ h, ∫ x, d.χ x * ((1 - θ x) * d.E h x) ∂μ
        = (∫ x, d.χ x * d.E h x ∂μ) - ∫ x, d.χ x * (θ x * d.E h x) ∂μ := fun h => by
      rw [← integral_sub (ok.χ.int (ok.Ei h)) (ok.χ.int (hθ.bm.int (ok.Ei h)))]
      exact integral_congr_ae (Eventually.of_forall fun x => by ring)
    simp only [Φ, conv, calW, calP, calQ, P, Q, phi, a]
    simp [m]
  refine ⟨θ, hθ, fun θ' hθ' => ?_⟩
  have := hmax θ' hθ'
  rwa [key θ hθ, key θ' hθ'] at this

/-! ### Necessary condition -/

/-- The positive part is convex: the line with the slope used in equation (6) lies below it,
also when the collector is exactly at its threshold. -/
lemma pos_ge {F a b c ε : ℝ} (hF : 0 ≤ F) :
    F * max (a - b) 0 + ε * (if b < a then F * -c else 0) ≤ F * max (a - ε * c - b) 0 := by
  split_ifs with h
  · rw [max_eq_left (by linarith)]
    have := mul_le_mul_of_nonneg_left (le_max_left (a - ε * c - b) 0) hF
    linarith
  · rw [max_eq_right (by linarith), mul_zero, mul_zero, add_zero]
    exact mul_nonneg hF (le_max_right _ _)

/-- A derivative at `0` of a function on `[0, 1]` with maximum at `0` is not positive. -/
lemma deriv_nonpos {f : ℝ → ℝ} {f' : ℝ} (hf : HasDerivAt f f' 0)
    (h : ∀ ε ∈ Icc (0 : ℝ) 1, f ε ≤ f 0) : f' ≤ 0 := by
  have t := hf.hasDerivWithinAt (s := Ioi 0)
  rw [hasDerivWithinAt_iff_tendsto_slope' (by simp)] at t
  refine le_of_tendsto t ?_
  filter_upwards [Ioc_mem_nhdsGT (zero_lt_one' ℝ)] with ε hε
  rw [slope_def_field, sub_zero]
  exact div_nonpos_of_nonpos_of_nonneg (by linarith [h ε ⟨hε.1.le, hε.2⟩]) hε.1.le

/-- First-order condition: `∫ D (θ' - θ) ≤ 0` for every admissible `θ'`. -/
theorem first_order {d : Data α ι} (ok : d.Ok μ) {w : ℝ} (hw : 0 ≤ w) {θ : α → ℝ}
    (hθ : IsOpt μ d w θ)
    {θ' : α → ℝ} (hθ' : Filt θ') :
    Integrable (fun x => adv μ d w θ x * (θ' x - θ x)) μ ∧
      ∫ x, adv μ d w θ x * (θ' x - θ x) ∂μ ≤ 0 := by
  classical
  let δ : α → ℝ := fun x => θ' x - θ x
  have δb : BM δ := by
    refine ⟨hθ'.meas.sub hθ.1.meas, 1, fun x => abs_le.mpr ⟨?_, ?_⟩⟩
    · linarith [hθ'.nonneg x, hθ.1.le_one x]
    · linarith [hθ'.le_one x, hθ.1.nonneg x]
  have iδ : ∀ h, Integrable (fun x => δ x * d.E h x) μ := fun h => δb.int (ok.Ei h)
  have iθ : ∀ h, Integrable (fun x => θ x * d.E h x) μ := fun h => hθ.1.bm.int (ok.Ei h)
  have i1 : ∀ h, Integrable (fun x => (1 - θ x) * d.E h x) μ := fun h =>
    ((ok.Ei h).sub (iθ h)).congr (Eventually.of_forall fun x => by
      simp only [Pi.sub_apply]; ring)
  -- integrals along the segment
  have L1 : ∀ m, BM m → ∀ h (ε : ℝ), ∫ x, m x * ((θ x + ε * δ x) * d.E h x) ∂μ
      = ∫ x, m x * (θ x * d.E h x) ∂μ + ε * ∫ x, m x * (δ x * d.E h x) ∂μ := by
    intro m hm h ε
    rw [← integral_const_mul, ← integral_add (hm.int (iθ h)) ((hm.int (iδ h)).const_mul ε)]
    exact integral_congr_ae (Eventually.of_forall fun x => by ring)
  have L2 : ∀ m, BM m → ∀ h (ε : ℝ), ∫ x, m x * ((1 - (θ x + ε * δ x)) * d.E h x) ∂μ
      = ∫ x, m x * ((1 - θ x) * d.E h x) ∂μ - ε * ∫ x, m x * (δ x * d.E h x) ∂μ := by
    intro m hm h ε
    rw [← integral_const_mul, ← integral_sub (hm.int (i1 h)) ((hm.int (iδ h)).const_mul ε)]
    exact integral_congr_ae (Eventually.of_forall fun x => by ring)
  have L0 : ∀ h (ε : ℝ), ∫ x, (θ x + ε * δ x) * d.E h x ∂μ
      = ∫ x, θ x * d.E h x ∂μ + ε * ∫ x, δ x * d.E h x ∂μ := fun h ε => by
    simpa using L1 (fun _ => 1) (BM.const 1) h ε
  -- derivative of each hour
  let u : ι → ℝ := fun h => ∫ x, d.s x * (θ x * d.E h x) ∂μ
  let u' : ι → ℝ := fun h => ∫ x, d.s x * (δ x * d.E h x) ∂μ
  let v : ι → ℝ := fun h => ∫ x, θ x * d.E h x ∂μ
  let v' : ι → ℝ := fun h => ∫ x, δ x * d.E h x ∂μ
  let a : ι → ℝ := fun h => ∫ x, d.χ x * ((1 - θ x) * d.E h x) ∂μ
  let c : ι → ℝ := fun h => ∫ x, d.χ x * (δ x * d.E h x) ∂μ
  let ph : ι → ℝ := fun h => 1 - d.β * (d.Ta h + d.R h * v h - d.Tref)
  let dP : ι → ℝ := fun h => d.η * u' h * ph h - d.η * u h * (d.β * (d.R h * v' h))
  let dQ : ι → ℝ := fun h => if d.U * (d.Tm - d.Ta h) < a h then d.F * -(c h) else 0
  have derP : ∀ h, HasDerivAt (fun ε : ℝ =>
      P μ d.s d.η d.β (d.R h) (d.Ta h) d.Tref (fun x => (θ x + ε * δ x) * d.E h x)) (dP h) 0 := by
    intro h
    have e : (fun ε : ℝ => P μ d.s d.η d.β (d.R h) (d.Ta h) d.Tref
        (fun x => (θ x + ε * δ x) * d.E h x)) = fun ε =>
        d.η * (u h + ε * u' h) * (1 - d.β * (d.Ta h + d.R h * (v h + ε * v' h) - d.Tref)) := by
      funext ε; simp only [P, phi, L1 d.s ok.s, L0, u, u', v, v']
    rw [e]
    have k1 : HasDerivAt (fun ε : ℝ => d.η * (u h + ε * u' h)) (d.η * u' h) 0 := by
      simpa using (((hasDerivAt_id (0 : ℝ)).mul_const (u' h)).const_add (u h)).const_mul d.η
    have k2 : HasDerivAt (fun ε : ℝ =>
        1 - d.β * (d.Ta h + d.R h * (v h + ε * v' h) - d.Tref)) (-(d.β * (d.R h * v' h))) 0 := by
      simpa using (((((((hasDerivAt_id (0 : ℝ)).mul_const (v' h)).const_add (v h)).const_mul
        (d.R h)).const_add (d.Ta h)).sub_const d.Tref).const_mul d.β).const_sub 1
    refine (k1.mul k2).congr_deriv ?_
    simp only [dP, ph, zero_mul, add_zero]; ring
  let Q0 : ι → ℝ := fun h => d.F * max (a h - d.U * (d.Tm - d.Ta h)) 0
  have lowQ : ∀ h (ε : ℝ), Q0 h + ε * dQ h ≤
      Q μ d.χ d.F d.U d.Tm (d.Ta h) (fun x => (1 - (θ x + ε * δ x)) * d.E h x) := by
    intro h ε
    have e : Q μ d.χ d.F d.U d.Tm (d.Ta h) (fun x => (1 - (θ x + ε * δ x)) * d.E h x)
        = d.F * max (a h - ε * c h - d.U * (d.Tm - d.Ta h)) 0 := by
      simp only [Q, L2 d.χ ok.χ, a, c]
    rw [e]
    exact pos_ge ok.F0
  -- a differentiable function below the value, equal to it at `ε = 0`
  let f : ℝ → ℝ := fun ε => calP μ d (fun x => θ x + ε * δ x) + w * ∑ h, (Q0 h + ε * dQ h)
  have der : HasDerivAt f (∑ h, dP h + w * ∑ h, dQ h) 0 := by
    refine (HasDerivAt.fun_sum fun h _ => derP h).add
      ((HasDerivAt.fun_sum fun h _ => ?_).const_mul w)
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (dQ h)).const_add (Q0 h)
  have np : ∑ h, dP h + w * ∑ h, dQ h ≤ 0 := by
    refine deriv_nonpos der fun ε hε => ?_
    have h0 : f 0 = calW μ d w θ := by
      simp only [f, calW, calQ, Q, Q0, a, zero_mul, add_zero]
    rw [h0]
    refine le_trans (b := calW μ d w (fun x => θ x + ε * δ x))
      (add_le_add_right (mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun h _ => lowQ h ε) hw) _) ?_
    refine hθ.2 _ ⟨hθ.1.meas.add (δb.meas.const_mul ε), fun x => ?_, fun x => ?_⟩
    · have e : θ x + ε * δ x = (1 - ε) * θ x + ε * θ' x := by simp only [δ]; ring
      rw [e]
      exact add_nonneg (mul_nonneg (by linarith [hε.2]) (hθ.1.nonneg x))
        (mul_nonneg hε.1 (hθ'.nonneg x))
    · have e : θ x + ε * δ x = (1 - ε) * θ x + ε * θ' x := by simp only [δ]; ring
      rw [e]
      nlinarith [hε.1, hε.2, hθ.1.le_one x, hθ'.le_one x]
  -- the derivative is `∫ D δ`
  let g : ι → α → ℝ := fun h x =>
    d.E h x * (p μ d.s d.η d.β (d.R h) (d.Ta h) d.Tref (fun y => θ y * d.E h y) x
      - w * q μ d.χ d.F d.U d.Tm (d.Ta h) (fun y => (1 - θ y) * d.E h y) x) * δ x
  have G : ∀ h, Integrable (g h) μ ∧ ∫ x, g h x ∂μ = dP h + w * dQ h := by
    intro h
    let k : ℝ := if d.U * (d.Tm - d.Ta h) < a h then d.F else 0
    have eg : g h = fun x => (d.η * ph h) * (d.s x * (δ x * d.E h x))
        - (d.η * (d.β * d.R h * u h)) * (δ x * d.E h x)
        - (w * k) * (d.χ x * (δ x * d.E h x)) := by
      funext x
      simp only [g, p, q, phi, k, ph, u, v, a]
      split_ifs <;> ring
    have j1 := (ok.s.int (iδ h)).const_mul (d.η * ph h)
    have j2 := (iδ h).const_mul (d.η * (d.β * d.R h * u h))
    have j3 := (ok.χ.int (iδ h)).const_mul (w * k)
    have j12 : Integrable (fun x => (d.η * ph h) * (d.s x * (δ x * d.E h x))
        - (d.η * (d.β * d.R h * u h)) * (δ x * d.E h x)) μ := j1.sub j2
    rw [eg]
    refine ⟨j12.sub j3, ?_⟩
    rw [integral_sub j12 j3, integral_sub j1 j2, integral_const_mul, integral_const_mul,
      integral_const_mul]
    simp only [dP, dQ, k, u', v', c]
    split_ifs <;> ring
  have ed : (fun x => adv μ d w θ x * (θ' x - θ x)) = fun x => ∑ h, g h x := by
    funext x; simp only [adv, g, δ, Finset.sum_mul]
  rw [ed]
  refine ⟨integrable_finsetSum _ fun h _ => (G h).1, ?_⟩
  rw [integral_finsetSum _ fun h _ => (G h).1, Finset.sum_congr rfl fun h _ => (G h).2,
    Finset.sum_add_distrib, ← Finset.mul_sum]
  exact np

lemma measurable_adv {d : Data α ι} (ok : d.Ok μ) (w : ℝ) (θ : α → ℝ) :
    Measurable (adv μ d w θ) := by
  classical
  have hp : ∀ h, Measurable
      (p μ d.s d.η d.β (d.R h) (d.Ta h) d.Tref (fun y => θ y * d.E h y)) := fun h =>
    ((ok.s.meas.mul_const _).sub_const _).const_mul _
  have hq : ∀ h, Measurable
      (q μ d.χ d.F d.U d.Tm (d.Ta h) (fun y => (1 - θ y) * d.E h y)) := fun h => by
    by_cases hc : d.U * (d.Tm - d.Ta h) < ∫ y, d.χ y * ((1 - θ y) * d.E h y) ∂μ
    · have e : q μ d.χ d.F d.U d.Tm (d.Ta h) (fun y => (1 - θ y) * d.E h y)
          = fun x => d.F * d.χ x := funext fun x => ite_eq_left hc
      rw [e]; exact ok.χ.meas.const_mul _
    · have e : q μ d.χ d.F d.U d.Tm (d.Ta h) (fun y => (1 - θ y) * d.E h y)
          = fun _ => 0 := funext fun x => ite_eq_right hc
      rw [e]; exact measurable_const
  exact Finset.measurable_sum _ fun h _ => (ok.Em h).mul ((hp h).sub ((hq h).const_mul w))

/-- **Proposition 4(b).** Where `D ≠ 0`, almost every wavelength goes whole to one device. -/
theorem split_condition {d : Data α ι} (ok : d.Ok μ) {w : ℝ} (hw : 0 ≤ w) {θ : α → ℝ}
    (hθ : IsOpt μ d w θ) :
    ∀ᵐ x ∂μ, (0 < adv μ d w θ x → θ x = 1) ∧ (adv μ d w θ x < 0 → θ x = 0) := by
  classical
  have Dm := measurable_adv ok w θ
  let θ' : α → ℝ := fun x =>
    if 0 < adv μ d w θ x then 1 else if adv μ d w θ x < 0 then 0 else θ x
  have hθ' : Filt θ' := by
    refine ⟨Measurable.ite (measurableSet_lt measurable_const Dm) measurable_const
      (Measurable.ite (measurableSet_lt Dm measurable_const) measurable_const hθ.1.meas),
      fun x => ?_, fun x => ?_⟩
    · simp only [θ']; split_ifs
      exacts [zero_le_one, le_rfl, hθ.1.nonneg x]
    · simp only [θ']; split_ifs
      exacts [le_rfl, zero_le_one, hθ.1.le_one x]
  obtain ⟨hi, hle⟩ := first_order ok hw hθ hθ'
  have h0 : ∀ x, 0 ≤ adv μ d w θ x * (θ' x - θ x) := fun x => by
    simp only [θ']
    split_ifs with h1 h2
    · exact mul_nonneg h1.le (sub_nonneg.mpr (hθ.1.le_one x))
    · exact mul_nonneg_of_nonpos_of_nonpos h2.le (by linarith [hθ.1.nonneg x])
    · simp
  have z := (integral_eq_zero_iff_of_nonneg h0 hi).mp
    (le_antisymm hle (integral_nonneg h0))
  filter_upwards [z] with x hx
  have hx' : adv μ d w θ x * (θ' x - θ x) = 0 := hx
  refine ⟨fun h => ?_, fun h => ?_⟩
  · have := (mul_eq_zero.mp hx').resolve_left h.ne'
    simp only [θ', ite_eq_left h] at this; linarith
  · have := (mul_eq_zero.mp hx').resolve_left h.ne
    simp only [θ', ite_eq_right (not_lt.mpr h.le), ite_eq_left h] at this; linarith

/-! ### Monotonicity in the value of heat -/

lemma calQ_le_zero {d : Data α ι} (ok : d.Ok μ) {θ : α → ℝ} (hθ : Filt θ) :
    calQ μ d θ ≤ calQ μ d (fun _ => 0) := by
  refine Finset.sum_le_sum fun h _ => mul_le_mul_of_nonneg_left (max_le_max ?_ le_rfl) ok.F0
  refine sub_le_sub_right (integral_mono ?_ ?_ fun x => ?_) _
  · refine ok.χ.int (((ok.Ei h).sub (hθ.bm.int (ok.Ei h))).congr (Eventually.of_forall fun x => ?_))
    simp only [Pi.sub_apply]; ring
  · simpa using ok.χ.int (ok.Ei h)
  · have := mul_nonneg (ok.χ0 x) (mul_nonneg (hθ.nonneg x) (ok.E0 h x))
    simp only; nlinarith

/-- **Corollary 2.** If the collector alone is optimal for `w₀`, it is optimal for every
`w ≥ w₀`. -/
theorem collector_monotone {d : Data α ι} (ok : d.Ok μ) {w₀ w : ℝ} (hw : w₀ ≤ w)
    (h : IsOpt μ d w₀ (fun _ => 0)) : IsOpt μ d w (fun _ => 0) := by
  refine ⟨h.1, fun θ hθ => ?_⟩
  have h1 := h.2 θ hθ
  have h2 := mul_le_mul_of_nonneg_right hw (sub_nonneg.mpr (calQ_le_zero ok hθ))
  unfold calW at h1 ⊢
  linarith

end Solar
