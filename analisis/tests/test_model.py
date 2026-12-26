import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import numpy as np, pytest, pvlib
import model as M

H = dict(zen=np.array([20., 40., 60., 75.]), doy=np.array([10, 100, 200, 300]), ps=np.full(4, 1e5), pw=np.array([4., 3, 1.5, 5]),
         o3=np.full(4, .27), aod500=np.array([.05, .1, .4, .2]), alpha=np.full(4, 1.3), ghi_c=np.array([1000., 750, 420, 200]),
         ghi=np.array([1000., 400, 250, 30]), dif=np.array([120., 350, 150, 30]), dni=np.array([937., 65, 200, 0]), dni_c=np.array([937., 850, 640, 500]))

def test_band_weights_partition():
    b = M.CFG["bands_nm"]
    assert np.allclose(sum(M.band_weights(p, q) for p, q in zip(b, b[1:])), M.W)

def test_band_weights_linear_exact():
    assert M.band_weights(433, 1777) @ (2 + 3 * M.LAM) == pytest.approx(2 * 1344 + 1.5 * (1777**2 - 433**2))

def test_cloud_monotone_and_bounded():
    T = M.cloud_transmittance(np.r_[0, np.geomspace(.01, 300, 200)])
    assert np.allclose(T[0], 1) and (np.diff(T, axis=0) <= 0).all() and (T >= 0).all()

def test_cloud_conservative_limit():
    """Sin absorción T = 1/(1 + (1-g)(1-rho) tau)."""
    T = M.cloud_transmittance([10.], r_um=1e-9, rho=np.full_like(M.LAM, .2))
    assert np.allclose(T, 1 / (1 + .14 * .8 * 10), rtol=1e-5)

def test_two_stream_against_ode():
    """La forma cerrada satisface el sistema de dos flujos integrado numéricamente."""
    from scipy.integrate import solve_bvp
    g, rho, tau = .86, .3, 4.; i = int(np.argmin(abs(M.LAM - 2000)))
    d = M.read_optics("Segelstein"); kap = np.exp(np.interp(np.log(M.LAM[i] / 1e3), np.log(d[:, 0]), np.log(d[:, 2])))
    u = 8 * np.pi * 10 * kap / (M.LAM[i] / 1e3); om = 1 - .5 * (1 + 2 * np.exp(-u) / u + 2 * (np.exp(-u) - 1) / u**2)
    a, b = 2 - om * (1 + g), om * (1 - g)
    s = solve_bvp(lambda t, y: [-a * y[0] + b * y[1], a * y[1] - b * y[0]], lambda p, q: [p[0] - 1, q[1] - rho * q[0]],
                  np.linspace(0, tau, 50), np.ones((2, 50)), tol=1e-9)
    assert s.sol(tau)[0] == pytest.approx(M.cloud_transmittance([tau], rho=np.full_like(M.LAM, rho))[0, i], rel=1e-6)

def test_broadband_closure():
    b, d, info = M.Spectra()(H)
    assert np.allclose(M.W @ d, H["dif"]) and np.allclose(M.W @ b, H["ghi"] - H["dif"]) and (b >= 0).all() and (d >= 0).all()

def test_clear_hour_keeps_clear_shape():
    s = M.Spectra(); b, d, _ = s(H); _, dc = s.clear(*[H[k] for k in ("zen", "doy", "ps", "pw", "o3", "aod500", "alpha")])
    assert np.allclose(d[:, 0] / d[:, 0].sum(), dc[:, 0] / dc[:, 0].sum())

def test_tilt_zero_identity():
    b, d, _ = M.Spectra()(H); assert np.allclose(M.tilt(b, d, H["zen"], H["zen"], M.ground_albedo(), 0.), b + d)

def test_response_normalised_on_am15g():
    x, y = M.am15g(); m = x <= 4000
    for s in M.normalised_responses().values():
        assert np.trapezoid(y[m] * np.interp(x[m], M.LAM, s), x[m]) / np.trapezoid(y[m], x[m]) == pytest.approx(1)

def test_spectrl2_reproduces_g173():
    """Con la atmósfera de G173 (AM1.5, 1,42 cm, 0,34 atm-cm, AOD 0,084), las fracciones por banda se acercan a la norma."""
    z = 48.19; x, y = M.am15g(); m = x <= 4000
    r = pvlib.spectrum.spectrl2(z, abs(z - 37), 37., .2, 101325., 1.5, 1.42, .34, .084, dayofyear=93)["poa_global"][:, 0]
    for p, q in ((400, 700), (700, 1100), (1100, 4000)):
        k = (x >= p) & (x <= q); ref = np.trapezoid(y[k], x[k]) / np.trapezoid(y[m], x[m])
        assert abs(M.band_weights(p, q) @ r / (M.W @ r) - ref) < .015

def test_marginal_value_matches_finite_difference():
    s = M.normalised_responses()["cSi"]; c = M.CFG["pv"]; b, d, _ = M.Spectra()(H); E = (b + d)[:, 0]; ta, ws = 30., 2.
    def P(E):
        G = M.W @ E; R, f, _ = M.pv_state(G, ta, ws); return (M.W * s) @ E * f
    G = M.W @ E; R, f, _ = M.pv_state(G, ta, ws); J = (M.W * s) @ E
    for i in (20, 60, 100):
        e = np.zeros_like(E); e[i] = 1e-3 / M.W[i]
        assert (P(E + e) - P(E - e)) / 2e-3 == pytest.approx(s[i] * f + c["gamma_per_K"] * R * J, rel=1e-5, abs=1e-8)

def test_glass_and_absorber_ranges():
    t, a = M.glass_transmittance(3.2), M.absorber(); assert (0 <= t).all() and (t < .93).all() and (0 < a).all() and (a < 1).all()

def test_heat_threshold():
    assert M.useful_heat(np.array([50.]), 20.)[0] == 0 and M.useful_heat(np.array([500.]), 20.)[0] > 0

def test_projection_constraints_and_optimality():
    """Cumple las dos integrales y ningún espectro factible perturbado tiene menor divergencia KL."""
    b, d, _ = M.Spectra()(H); par = np.array([470., 200, 118, 15.5]); b2, d2, u, v = M.project(b, d, par); E, F = b + d, b2 + d2
    assert np.allclose(M.PAR @ F, par) and np.allclose(M.W @ F, H["ghi"])
    inner = (M.PAR == 0) | np.isclose(M.PAR, M.W); kl = lambda X: (M.W * X[:, 0]) @ np.log(X[:, 0] / E[:, 0])
    rng = np.random.default_rng(0); A = np.array([M.W, M.PAR])[:, inner]
    for _ in range(200):
        z = rng.normal(size=inner.sum()); z -= A.T @ np.linalg.solve(A @ A.T, A @ z); X = F.copy()
        X[inner, 0] += 1e-3 * z * F[inner, 0].min() / abs(z).max()
        assert kl(X) >= kl(F) - 1e-9


def test_projection_bands():
    """Con una banda equivale a `project`; con dos cumple las tres integrales y minimiza la divergencia KL."""
    b, d, _ = M.Spectra()(H); E = b + d; G = M.W @ E; par = np.array([470., 200, 118, 15.5]); one = sum(M.project_bands(b, d, M.PAR[None], [par, G])[:2]); assert np.allclose(one, sum(M.project(b, d, par)[:2]))
    uv = M.band_weights(315, 400); B = np.vstack([uv, M.PAR]); u0 = 1.2 * (uv @ E); b2, d2, c, ok = M.project_bands(b, d, B, [u0, par, G]); F = b2 + d2
    assert ok.all() and np.allclose(uv @ F, u0) and np.allclose(M.PAR @ F, par) and np.allclose(M.W @ F, G)
    p = B / M.W; inner = (((p == 0) | np.isclose(p, 1)).all(0)); A = np.vstack([B, M.W])[:, inner]; rng = np.random.default_rng(1); kl = lambda X: (M.W * X[:, 0]) @ np.log(X[:, 0] / E[:, 0])
    for _ in range(100):
        z = rng.normal(size=inner.sum()); z -= A.T @ np.linalg.solve(A @ A.T, A @ z); X = F.copy(); X[inner, 0] += 1e-3 * z * F[inner, 0].min() / abs(z).max(); assert kl(X) >= kl(F) - 1e-9


def test_zones_classification():
    import pandas as pd
    from zones import classify
    a = pd.Series(range(9)); assert (classify(a, a).value_counts() == 3).all()
    z = classify(a, -a); assert (z == "opposite").sum() == 6 and not z.isin(["both_high", "both_low"]).any()


def test_heat_balance_marginal_matches_finite_difference():
    """La derivada con balance térmico coincide con recalcular la potencia tras añadir luz."""
    import sensitivity as Z
    k = -M.CFG["pv"]["gamma_per_K"]; s = Z.s0; a = np.interp(M.LAM, [1100, 1200], [.93, .6]); h = {"ta": np.array([28.]), "ws": np.array([2.])}
    E = np.interp(M.LAM, *M.am15g())[:, None]; Rp = M.pv_state(M.W @ E, h["ta"], h["ws"])[0] / (.93 - Z.ETA * .95)
    def power(X):
        p = 0.
        for _ in range(200): p = Z.ETA * ((M.W * s) @ X) * (1 - k * (h["ta"] + Rp * ((M.W * a) @ X - p) - 25))   # punto fijo
        return float(p[0])
    m, _ = Z.heat_balance(E, h, .6)
    for i in (30, 60, 80, 100):
        d = E.copy(); d[i] += 1e-3; num = (power(d) - power(E)) / 1e-3 / M.W[i]
        assert abs(num - Z.ETA * m[i] / float(E[i, 0])) < 1e-6


def test_ground_validation_consistency():
    """Las bandas en 300-1650 nm suman exactamente 1 en todas las configuraciones y coinciden con ground_validation.json."""
    import json, pandas as pd
    res = Path(__file__).resolve().parents[1] / "results"
    if not (res / "ground_bands.csv").exists():
        pytest.skip("ground_bands.csv not generated")
    gb = pd.read_csv(res / "ground_bands.csv")
    for col in ("wiser", "pow_proj", "pow_free", "pow_clr", "loc_proj", "loc_free", "loc_clr"):
        assert gb[col].sum() == pytest.approx(1.0, abs=1e-6)
    gv = json.loads((res / "ground_validation.json").read_text())
    assert gv["broadband"]["hours"] > 300
    assert abs(gv["technologies"]["g175"]["full"]["pow_proj"] - gv["technologies"]["g175"]["full"]["wiser"]) < 0.005
    assert gv["technologies"]["g175"]["full"]["pow_proj_rmse"] > 0.01   # un error horario casi nulo delataría circularidad


def test_ground_validation_does_not_use_measured_spectrum(tmp_path):
    """Alterar el espectro medido cambia la comparación, pero ninguna salida del modelo.

    Sin el control entre instrumentos, que solo elige horas y sí depende del espectro medido.
    """
    import pandas as pd, validate_ground as V
    d = tmp_path / "data"; d.mkdir(); src = Path(__file__).resolve().parents[1] / "data"
    if not (src / "srrl_hourly_2023.parquet").exists():
        pytest.skip("sin datos de SRRL")
    w = pd.read_parquet(src / "srrl_hourly_2023.parquet"); c = [k for k in w.columns if "MS-7XX" in k and 400 <= int(k.split("(")[1].split()[0]) <= 700]
    pd.read_parquet(src / "golden_power_2023.parquet").to_parquet(d / "golden_power_2023.parquet")
    w.to_parquet(d / "srrl_hourly_2023.parquet"); a = V.run(d, tmp_path / "a", check=None)
    w[c] *= 1.2; w.to_parquet(d / "srrl_hourly_2023.parquet"); b = V.run(d, tmp_path / "b", check=None)
    for t in a["technologies"]:
        x, y = a["technologies"][t]["full"], b["technologies"][t]["full"]
        assert x["wiser"] != y["wiser"]
        for k in ("pow_proj", "pow_free", "pow_clr", "loc_proj", "loc_free"):
            assert x[k] == pytest.approx(y[k], rel=1e-12)
        for k, v in a["standard_methods"][t].items():
            assert v["mean"] == pytest.approx(b["standard_methods"][t][k]["mean"], rel=1e-12)


def test_pvspec2_reference_values():
    """Valores publicados en el README de PVSPEC2 v0.1.0."""
    import validate_ground as V
    x = V.pvspec2(np.array([1.5, 3.]), np.array([.7, .4]), np.array([2., 1.]), "monosi")
    assert x == pytest.approx([1.00442318, 1.02869074], abs=1e-8)


def test_second_site_consistency():
    p = Path(__file__).resolve().parents[1] / "results/second_site.json"
    r = json.loads(p.read_text())
    for s in r.values():
        for k in ("measured", "pow_free", "pow_proj"):
            assert abs(sum(b[k] for b in s["bands"].values()) - 1) < 2e-3
        for t in s["technologies"].values():
            for k in ("pow_free", "pow_proj"):
                assert abs(t[k]["mean"] - t["measured"] - t[k]["diff"]) < 1e-9 and t[k]["diff_ci"][0] <= t[k]["diff"] <= t[k]["diff_ci"][1]


def test_second_site_window_metric_recovers_model():
    """Si la medición fuera el propio modelo corregido, su diferencia y su error deben anularse."""
    import pandas as pd, validate_ground as V, validate_second_site as W
    f = Path(W.__file__).parent / "data/florianopolis_power.parquet"
    if not f.exists():
        pytest.skip("faltan los datos de POWER de Florianópolis")
    p = pd.read_parquet(f).loc["2018-03-01":"2018-03-20"]
    mid = p.index + pd.Timedelta(minutes=30); z = pvlib.solarposition.get_solarposition(mid, W.LAT, W.LON)["zenith"].to_numpy(); q = W.inputs_ok(p, z)
    p, z, d = p[q], z[q], mid[q].dayofyear.to_numpy(float); b, f, _ = M.Spectra()(V._power_inputs(p.assign(zen=z, doy=d))); b, f, _, _ = M.project(b, f, p.ALLSKY_SFC_PAR_TOT.to_numpy(float))
    r = W.compare(V._interp_1nm(b + f, W.WL), p, z, d, n_boot=50)["technologies"]["g175"]
    assert abs(r["pow_proj"]["diff"]) < 1e-12 and r["pow_proj"]["rmse"] < 1e-12 and r["pow_free"]["rmse"] > 1e-4


def test_wavelength_weighted_meets_constraints():
    """Las dos variantes de SE-6 cumplen total y PAR; con peso constante, la A es la proyección actual (salvo el nodo frontera)."""
    import wavelength_weighted as Q
    b, d, _ = M.Spectra()(H); E = b + d; par = (M.PAR @ E) * np.array([1.01, 1.05, .98, 1.08]); r = np.random.default_rng(0); A = r.normal(size=(len(M.LAM), 6)) * .1
    for Z, _ in (Q.weighted(E, par, .05 + r.random(len(M.LAM))), Q.covariance(E, par, A @ A.T + 1)):
        assert (Z > 0).all() and np.allclose(M.W @ Z, M.W @ E, rtol=1e-8) and np.allclose(M.PAR @ Z, par, rtol=1e-8)
    p = M.project(b, d, par); assert np.allclose(Q.weighted(E, par, np.ones(len(M.LAM)))[0], p[0] + p[1], rtol=5e-3)


def test_missing_code_is_not_averaged():
    r = json.loads((Path(__file__).resolve().parents[1] / "results/ground_validation.json").read_text())["instrument_check"]
    assert r["missing_code"] == 18 and r["hours_before"] - r["removed"] == 3548
