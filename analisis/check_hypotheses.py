"""Hipótesis de las Proposiciones 1-4 en los datos, y contraejemplos cuando se quita una hipótesis.

Los enunciados están probados en lean/. Aquí se comprueba que se aplican a los espectros del artículo
(muestra aleatoria de horas) y que las hipótesis señaladas como necesarias lo son.
"""
import json
from pathlib import Path
import numpy as np
import model as M, sensitivity as V

HERE = Path(__file__).parent


def cloud(w, rho, g, tau):
    g1, g2 = 2 - w * (1 + g), w * (1 - g); k = np.sqrt(max(g1**2 - g2**2, 0.))
    return 1 / (np.cosh(k * tau) + (g1 - rho * g2) * (tau if k == 0 else np.sinh(k * tau) / k))


def counterexamples():
    """Cada entrada es True si la conclusión falla al quitar la hipótesis indicada."""
    o = {}
    o["P1_rho_igual_a_1"] = bool(np.allclose([cloud(1, 1, .86, t) for t in (0, 1, 10)], 1))           # C no decrece
    o["P1_g_igual_a_1"] = bool(np.allclose([cloud(1, .15, 1, t) for t in (0, 1, 10)], 1))
    # dos longitudes de onda de peso 1
    P = lambda s, f, eta=.2, b=.0035, R=.04, Ta=25: eta * (s @ f) * (1 - b * (Ta + R * f.sum() - 25))
    p = lambda s, f, eta=.2, b=.0035, R=.04, Ta=25: eta * (s * (1 - b * (Ta + R * f.sum() - 25)) - b * R * (s @ f))
    s = np.array([1., .5]); f = np.array([1e4, 1e4]); phi = 1 - .0035 * .04 * f.sum()                 # phi < 0
    o["P3_phi_negativa"] = bool(phi < 0 and (p(s, f)[1] < 0) != (s[1] < .0035 * .04 * (s @ f) / phi))
    o["P3_J_nula"] = bool(p(np.zeros(2), np.array([1., 1.]))[0] == 0)                                 # s = 0 y p no es < 0
    # corolario 1: sin valor negativo en el extremo derecho no hay umbral
    x = np.linspace(0, 1, 101); o["C1_extremo_no_negativo"] = bool((x >= 0).all() and not (x[x < 1] < 0).any())
    # proposición 4(b): necesaria, no suficiente. Una longitud de onda, 800 W/m2, w = 0.25:
    # theta = 0 cumple la condición (D < 0), pero theta = 1 vale más
    s, f, w, F, chi, loss = np.ones(1), np.array([800.]), .25, .92, .9, 400.
    D0 = f[0] * (p(s, 0 * f)[0] - w * F * chi); W0 = w * F * (chi * f[0] - loss); W1 = P(s, f)
    o["P4_condicion_no_suficiente"] = bool(D0 < 0 and W1 > W0)
    return o


def data(n=20000, seed=7):
    """Comprueba en n horas aleatorias lo que los enunciados suponen de los datos."""
    d = V.sample(n, seed); h = V.R.inputs(d); par = d.ALLSKY_SFC_PAR_TOT.to_numpy(float); c = M.CFG["pv"]
    b, f, info = M.Spectra()(h); E0 = b + f; *_, u, v = M.project(b, f, par); E = V.poa(h, par, M.Spectra()); s, L = V.s0, M.LAM
    G = M.W @ E; R, phi, _ = M.pv_state(G, h["ta"], h["ws"]); J = (M.W * s) @ E
    pbar = V.ETA * (s * (E @ phi) + c["gamma_per_K"] * (E @ (R * J))) / E.sum(1)
    g = M.W @ E0; a1 = M.PAR @ E0
    return dict(hours=int(E.shape[1]), response_min=float(s.min()), response_max=float(s.max()), response_zero_from_nm=float(L[np.where(s > 0)[0][-1] + 1]),
                chi_min=float(V.R.OPT.min()), chi_max=float(V.R.OPT.max()), spectrum_min=float(E.min()), spectrum_min_at_4000nm=float(E[-1].min()),
                model_spectrum_min=float(E0.min()), J_min=float(J.min()), phi_min=float(phi.min()), par_min=float(par.min()), rest_min=float((h["ghi"] - par).min()),
                correction_factors_min=float(min(u.min(), v.min())), air_temperature_max=float(np.max(h["ta"])), pbar_max=float(pbar.max()), pbar_4000nm=float(pbar[-1]),
                sign_changes=int((np.diff(np.sign(pbar)) != 0).sum()))


if __name__ == "__main__":
    r = {"data": data(), "conclusion_fails_without_hypothesis": counterexamples()}
    x = r["data"]; ok = dict(s_bounded_nonneg=x["response_min"] >= 0, chi_nonneg=x["chi_min"] >= 0, E_nonneg=x["spectrum_min"] >= 0, model_E_positive=x["model_spectrum_min"] > 0, bands_positive=min(x["par_min"], x["rest_min"]) > 0,
                             J_positive=x["J_min"] > 0, phi_positive=x["phi_min"] > 0, corollary1=x["pbar_max"] >= 0 > x["pbar_4000nm"] and x["spectrum_min_at_4000nm"] > 0)
    r["hypotheses_hold"] = {k: bool(v) for k, v in ok.items()}
    (HERE / "results/hypotheses.json").write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1))
