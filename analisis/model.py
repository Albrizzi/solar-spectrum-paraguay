"""Modelo espectral: cielo claro (SPECTRL2), nube de dos flujos, conversión fotovoltaica y térmica."""
import json, re
from pathlib import Path
import numpy as np
import pvlib

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "config.json").read_text())
HC_Q = 1239.841984  # eV nm


def _wavelengths():
    from pvlib.spectrum import spectrl2
    return np.asarray(spectrl2(30., 30., 0., .2, 101325., 1.15, 1.4, .34, .1, dayofyear=80)["wavelength"], float)


LAM = _wavelengths()
W = np.empty_like(LAM)                       # pesos del trapecio: integral = W @ f
W[1:-1] = (LAM[2:] - LAM[:-2]) / 2; W[0] = (LAM[1] - LAM[0]) / 2; W[-1] = (LAM[-1] - LAM[-2]) / 2


def band_weights(a, b):
    """Pesos exactos para integrar en [a, b] la interpolante lineal a trozos definida en LAM."""
    w = np.zeros_like(LAM)
    for i in range(len(LAM) - 1):
        l, r = max(a, LAM[i]), min(b, LAM[i + 1])
        if r <= l:
            continue
        h = LAM[i + 1] - LAM[i]; m = ((l + r) / 2 - LAM[i]) / h
        w[i] += (r - l) * (1 - m); w[i + 1] += (r - l) * m
    return w


def read_optics(name):
    t = (HERE / "data/optics" / f"{name}.yml").read_text()
    rows = [[float(x) for x in l.split()] for l in t.splitlines() if re.match(r"^\s+[\d.]", l)]
    return np.array([r for r in rows if len(r) == max(map(len, rows))])


def glass_transmittance(mm, name="Rubin-lowiron"):
    """Lámina plana a incidencia normal, con reflexiones internas incoherentes."""
    x = LAM / 1000; d = read_optics(name)
    n = 1.5130 - 0.003169 * x**2 + 0.003962 / x**2
    k = np.interp(x, d[:, 0], d[:, -1])
    r = ((n - 1) ** 2 + k**2) / ((n + 1) ** 2 + k**2); a = np.exp(-4 * np.pi * k * mm * 1000 / x)
    return (1 - r) ** 2 * a / (1 - (r * a) ** 2)


def absorber(cfg=None):
    c = cfg or CFG["thermal"]
    return c["alpha_low"] + (c["alpha_high"] - c["alpha_low"]) / (1 + np.exp(np.log(LAM / 1000 / c["cutoff_um"]) / c["width"]))


def ground_albedo(cfg=CFG):
    g = cfg["ground_albedo"]
    return np.where(LAM < 700, g["below_700nm"], np.where(LAM <= 1400, g["700_1400nm"], g["above_1400nm"]))


def cloud_transmittance(tau, r_um=None, g=None, rho=None):
    """T(lambda; tau) con iluminación difusa y rebotes entre suelo y nube. Forma (tau, lambda)."""
    r_um = r_um or CFG["droplet_radius_um"]; g = g or CFG["asymmetry"]
    rho = ground_albedo() if rho is None else rho
    d = read_optics("Segelstein"); kap = np.exp(np.interp(np.log(LAM / 1000), np.log(d[:, 0]), np.log(d[:, 2])))
    u = 8 * np.pi * r_um * kap / (LAM / 1000)
    qa = np.where(u > 1e-3, 1 + 2 * np.exp(-u) / np.maximum(u, 1e-9) + 2 * np.expm1(-u) / np.maximum(u, 1e-9) ** 2, 2 * u / 3)
    om = 1 - qa / 2
    g1 = 2 - om * (1 + g); g2 = om * (1 - g); k = np.sqrt((g1 - g2) * (g1 + g2))
    t = np.atleast_1d(tau)[:, None]; x = np.minimum(k * t, 600.)
    sk = np.where(k * t > 1e-6, np.sinh(x) / k, t)
    return 1 / (np.cosh(x) + (g1 - rho * g2) * sk)


def ideal_eqe(eg):
    """EQE idealizada: 0,90 sobre la banda prohibida, con caída azul bajo 450 nm y borde de 30 meV."""
    e = HC_Q / LAM
    return .90 / (1 + np.exp(-(e - eg) / .015)) * np.clip((LAM - 300) / 150, 0, 1)


def responses():
    """Respuesta espectral relativa (por vatio incidente); la escala se fija después con AM1.5G."""
    si = pvlib.spectrum.get_example_spectral_response(LAM).to_numpy()
    out = {"cSi": np.maximum(si, 0)}
    for n, eg in {"g115": 1.15, "g145": 1.45, "g160": 1.60, "g175": 1.75}.items():
        out[n] = ideal_eqe(eg) * LAM / HC_Q
    return out


def am15g():
    """AM1.5G de ASTM G173 promediado sobre los nodos del modelo, integrado hasta 4000 nm."""
    s = pvlib.spectrum.get_reference_spectra(standard="ASTM G173-03")["global"]
    x = s.index.to_numpy(float); y = s.to_numpy(float)
    return x, y


def normalised_responses():
    """s(lambda) = S(lambda)/media de S ponderada por AM1.5G: vale 1 en promedio en condiciones estándar."""
    x, y = am15g(); m = x <= 4000; x, y = x[m], y[m]; out = {}
    for n, s in responses().items():
        out[n] = s / (np.trapezoid(y * np.interp(x, LAM, s), x) / np.trapezoid(y, x))
    return out


class Spectra:
    """Espectros horarios (lambda, n) de haz y difusa, normalizados a las componentes de CERES."""

    def __init__(self, cfg=CFG, mode="cloud", ssa=None, rho_cloud=None, r_um=None):
        self.c, self.mode, self.ssa = cfg, mode, ssa or cfg["aerosol_ssa_400nm"]
        self.tau = np.r_[0, np.geomspace(.05, cfg["tau_max"], cfg["tau_nodes"] - 1)]
        rc = np.full_like(LAM, cfg["cloud_ground_albedo"]) if rho_cloud is None else rho_cloud
        self.T = cloud_transmittance(self.tau, r_um=r_um, rho=rc)
        self.rho = ground_albedo(cfg)

    def clear(self, zen, doy, ps_pa, pw_cm, o3_cm, aod500, alpha):
        am = pvlib.atmosphere.get_relative_airmass(zen)
        r = pvlib.spectrum.spectrl2(apparent_zenith=zen, aoi=zen, surface_tilt=0., ground_albedo=self.rho[:, None],
                                    surface_pressure=ps_pa, relative_airmass=am, precipitable_water=pw_cm, ozone=o3_cm,
                                    aerosol_turbidity_500nm=aod500, dayofyear=doy, scattering_albedo_400nm=self.ssa, alpha=alpha)
        return r["dni"] * np.cos(np.radians(zen)), r["dhi"]

    def __call__(self, h):
        """h: dict con zen, doy, ps, pw, o3, aod500, alpha, ghi, dif, ghi_c, dni, dni_c."""
        b, d = self.clear(h["zen"], h["doy"], h["ps"], h["pw"], h["o3"], h["aod500"], h["alpha"])
        Bc, Dc = W @ b, W @ d; tot = Bc + Dc
        B = np.maximum(h["ghi"] - h["dif"], 0); D = h["ghi"] - B
        info = {"raw_ratio": tot / h["ghi_c"]}
        if self.mode == "am15":
            x, y = am15g(); s = np.interp(LAM, x, y); s = (s / (W @ s))[:, None]
            return s * B, s * D, info
        if self.mode == "clear":
            s = (b + d) / tot
            return s * B, s * D, info
        w = np.clip(h["dni"] / np.maximum(h["dni_c"], 1e-6), 0, 1); f = 1 - w
        kc = h["ghi"] / h["ghi_c"]
        target = np.where(f > 1e-6, (kc - w) / np.maximum(f, 1e-6), 1.)
        F = (self.T * W) @ (b + d) / tot                         # (tau, n), decreciente en tau
        info["clipped"] = (target > 1) | (target < F[-1])
        t = np.clip(target, F[-1], 1.)
        n = len(t); j = np.clip((F > t).sum(0) - 1, 0, len(self.tau) - 2); c = np.arange(n)
        q = np.clip((F[j, c] - t) / np.maximum(F[j, c] - F[j + 1, c], 1e-12), 0, 1)
        T = self.T[j].T * (1 - q) + self.T[j + 1].T * q          # misma interpolación: cierre exacto
        dif = w * d + f * (b + d) * T
        info["tau"] = self.tau[j] * (1 - q) + self.tau[j + 1] * q; info["f"] = f
        return b / np.maximum(Bc, 1e-9) * B, dif / (W @ dif) * D, info


PAR = band_weights(400, 700)


def project(b, d, par):
    """Proyección de mínima entropía relativa sobre {energía total, energía en 400-700 nm}.

    En el continuo es un factor por banda. En la malla, los nodos frontera mezclan ambos factores y
    el sistema 2x2 conserva exactamente las dos integrales. Devuelve haz, difusa y los dos factores.
    """
    E = b + d; p = PAR / W; q = 1 - p
    a11, a12 = (PAR * p) @ E, (PAR * q) @ E                    # PAR = u a11 + v a12
    a21, a22 = (W * p) @ E, (W * q) @ E                        # G   = u a21 + v a22
    G = W @ E; det = a11 * a22 - a12 * a21
    u = (par * a22 - a12 * G) / det; v = (a11 * G - a21 * par) / det
    ok = np.isfinite(u) & np.isfinite(v) & (u > 0) & (v > 0)
    u, v = np.where(ok, u, 1.), np.where(ok, v, 1.)
    k = p[:, None] * u + q[:, None] * v
    return b * k, d * k, u, v


def project_bands(b, d, bands, targets):
    """Proyección de mínima entropía relativa con una banda más por fila de `bands` (pesos de cuadratura) y el resto.

    `targets`: energía de cada banda y, en la última fila, la total. Generaliza `project`; devuelve además
    los factores y las horas resueltas (donde algún factor no es positivo se deja el espectro sin cambio).
    """
    E = b + d; p = np.vstack([bands / W, 1 - (bands / W).sum(0)]); m = np.vstack([bands, W])
    A = np.einsum("ki,ji,ih->hkj", m, p, E); y = np.asarray(targets, float).T
    c = np.linalg.solve(A, y[:, :, None])[:, :, 0]; ok = np.isfinite(c).all(1) & (c > 0).all(1); c[~ok] = 1.
    k = p.T @ c.T
    return b * k, d * k, c.T, ok


def tilt(b, d, zen, aoi, rho, beta):
    """Haz geométrico y difusa isótropa; el suelo refleja con su albedo espectral."""
    cb = np.cos(np.radians(beta))
    rb = np.maximum(np.cos(np.radians(aoi)), 0) / np.cos(np.radians(zen))
    return b * rb + d * (1 + cb) / 2 + rho[:, None] * (b + d) * (1 - cb) / 2


def pv_state(G, ta, ws, cfg=None):
    c = cfg or CFG["pv"]
    R = 1 / (c["U0"] + c["U1"] * ws); tc = ta + R * G
    return R, 1 + c["gamma_per_K"] * (tc - 25), tc


def useful_heat(G_abs, ta, cfg=None, Tm=None, UL=None):
    c = cfg or CFG["thermal"]
    return np.maximum(c["F"] * (G_abs - (UL or c["UL"]) * ((Tm or c["Tm_C"]) - ta)), 0)
