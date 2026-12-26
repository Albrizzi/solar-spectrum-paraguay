"""Figuras vectoriales del artículo.

Cada color tiene un solo significado: azul, electricidad; naranja, calor; gris, luz incidente.
Las bandas del espectro, las zonas y los absorbedores usan otras escalas.
"""
import argparse, json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib import patheffects
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch, Rectangle
from shapely.geometry import shape

HERE = Path(__file__).resolve().parent
PV, HEAT, SUN = "#1f5fbf", "#e0582b", "#8b8f98"
INK, INK2, GRID, EDGE = "#1d2433", "#5d6575", "#e9ebef", "#b9bec8"
BANDS = ("#6a4ce2", "#e3a008", "#d1495b", "#7a2e4a")
HIGH, LOW = "#e3a008", "#5a4a9c"
ramp = lambda *c: LinearSegmentedColormap.from_list("r", c)
GOLDS, BLUES, REDS, VIOLETS = ramp("#fdf0c8", "#f2c14b", "#d98e04", "#8f5202"), ramp("#dbe8fa", "#83aee6", "#2f6fd0", "#123a7a"), ramp("#fde3d6", "#f4a27f", "#e0582b", "#8c2b0d"), ramp("#e8e3f7", "#ada0e0", "#6f5cc0", "#38286f")
HALO = [patheffects.withStroke(linewidth=2.6, foreground="white")]
MONTHS = list("JFMAMJJASOND")
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "font.size": 8, "axes.edgecolor": EDGE, "axes.linewidth": .7,
                     "axes.labelcolor": INK2, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 2.5, "ytick.major.size": 0, "xtick.major.width": .6, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": .7, "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 7.5, "legend.handlelength": 1.6, "axes.titlesize": 8.8, "axes.titlelocation": "left",
                     "axes.titlepad": 8, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round", "pdf.fonttype": 42, "hatch.linewidth": .7})


def title(a, letter, text, sub=None):
    """Título con la letra del panel en negrita y las unidades en gris."""
    a.set_title(f"$\\bf{{{letter}}}$  {text}" + ("\n" if sub else ""))
    if sub: a.annotate(sub, (0, 1), (0, 6), xycoords="axes fraction", textcoords="offset points", color=INK2, fontsize=7.2)


def visible_rgb(nm):
    """Color aproximado de una longitud de onda, aclarado; gris fuera de 380-750 nm."""
    k = np.array([(380, .52, .35, .85), (440, .32, .40, .95), (490, .15, .72, .88), (520, .25, .80, .45), (570, .85, .88, .20), (590, .99, .80, .15), (620, .98, .50, .18), (680, .90, .22, .20), (750, .70, .20, .25)])
    rgb = np.stack([np.interp(nm, k[:, 0], k[:, i]) for i in (1, 2, 3)], -1); rgb = 1 - .62 * (1 - rgb); base = np.array([.88, .89, .91])
    s = np.clip(np.minimum((nm - 360) / 40, (790 - nm) / 70), 0, 1)[..., None]; return s * rgb + (1 - s) * base


def outline(polys):
    v, k = [], []
    for p in polys:
        q = np.asarray(p.exterior.coords); v.append(q); k += [MPath.MOVETO] + [MPath.LINETO] * (len(q) - 2) + [MPath.CLOSEPOLY]
    return MPath(np.vstack(v), k)


def map_axes(a, country, first):
    a.grid(False); a.set(xlim=(-63.0, -53.9), ylim=(-27.95, -18.95), aspect=1 / np.cos(np.radians(23.4)), xticks=(-62, -58, -54), yticks=(-27, -23, -19))
    a.set_xticklabels(["62°W", "58°W", "54°W"]); a.set_yticklabels(["27°S", "23°S", "19°S"] if first else []); a.tick_params(length=0, labelsize=7)
    for s in a.spines.values(): s.set_visible(False)
    a.add_patch(PathPatch(country, facecolor="none", edgecolor=INK, lw=.8, joinstyle="round", zorder=5))


def main(r):
    f = r / "figures"; f.mkdir(exist_ok=True); s = pd.read_csv(r / "spectra.csv"); m = json.loads((r / "metrics.json").read_text()); x = s.lambda_nm / 1000; c = pd.read_csv(r / "cells.csv")
    save = lambda fig, n: (fig.savefig(f / f"{n}.pdf", bbox_inches="tight", pad_inches=.03, dpi=400), plt.close(fig))
    g = json.load(open(HERE / "data/paraguay.geojson")); g = shape(g["features"][0]["geometry"] if "features" in g else g.get("geometry", g)); country = outline(list(getattr(g, "geoms", [g])))
    clip = lambda a, i: i.set_clip_path(PathPatch(country, transform=a.transData))
    # mapas: las celdas se recortan en la frontera
    fig, ax = plt.subplots(1, 4, figsize=(7.4, 2.75), layout="constrained"); u = "kWh m$^{-2}$ yr$^{-1}$"
    for a, l, v, t, q, cm in zip(ax, "abcd", (c.ghi_total, c.pv, c.heat, c.J_g175 / c.poa / 1e3), ("Irradiation", "Electricity", "Useful heat", "Spectral factor"), (u, u, u, "1.75 eV absorber"), (GOLDS, BLUES, REDS, VIOLETS)):
        z = np.full((11, 11), np.nan); z[(c.lat + 28.5).round().astype(int), (c.lon + 63.5).round().astype(int)] = v
        i = a.pcolormesh(np.arange(-64, -52), np.arange(-29, -17), np.ma.masked_invalid(z), cmap=cm, edgecolors="white", linewidth=.35); clip(a, i); map_axes(a, country, a is ax[0]); title(a, l, t, q)
        b = fig.colorbar(i, ax=a, orientation="horizontal", shrink=.82, aspect=22, pad=.02); b.outline.set_visible(False); b.ax.tick_params(length=0, labelsize=7); b.locator = matplotlib.ticker.MaxNLocator(3); b.update_ticks(); b.solids.set_edgecolor("face")
    save(fig, "maps")
    # acuerdo entre fuentes por tercios (zones.py); sin orden de lugares
    if (r / "zones.csv").exists():
        z = pd.read_csv(r / "zones.csv"); fig, ax = plt.subplots(1, 2, figsize=(5.4, 3.2), layout="constrained")
        st = {"both_high": (HIGH, "", "white", "Both sources: upper third"), "both_low": (LOW, "////", "white", "Both sources: lower third"), "opposite": ("white", "xxxxx", INK2, "Opposite thirds"), "mixed": ("#e6e8ec", "", "white", "Other cells")}
        for a, l, v, t in zip(ax, "ab", ("ghi", "pv"), ("Irradiation", "Electricity")):
            for q in z.itertuples(): col, h, e, _ = st[getattr(q, v)]; i = a.add_patch(Rectangle((q.lon - .5, q.lat - .5), 1, 1, facecolor=col, hatch=h, edgecolor=e, linewidth=.6)); clip(a, i)
            map_axes(a, country, a is ax[0]); title(a, l, t)
        fig.legend(handles=[Rectangle((0, 0), 1, 1, facecolor=c0, hatch=h, edgecolor=e, label=n) for c0, h, e, n in st.values()], loc="outside lower center", ncol=2)
        save(fig, "zones")
    # densidades: el fondo muestra el color aproximado de cada longitud de onda
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), layout="constrained", width_ratios=(1.75, 1)); a = ax[0]
    area = a.fill_between(x, s.poa, facecolor="none", edgecolor="none"); w = np.linspace(300, 2500, 2200); i = a.imshow(visible_rgb(w)[None], extent=(.3, 2.5, 0, 3.5), aspect="auto", zorder=1, interpolation="bilinear"); i.set_clip_path(area.get_paths()[0], a.transData)
    a.plot(x, s.poa, color=SUN, lw=.8, zorder=2)
    for k, col in (("heat", HEAT), ("pv", PV)): a.plot(x, s[k], color=col, lw=1.8, zorder=4, path_effects=HALO)
    a.set(xlim=(.3, 2.5), ylim=(0, 3.5), xlabel="Wavelength (µm)", xticks=(.4, .7, 1.1, 1.5, 2, 2.5)); title(a, "a", "What arrives and what is converted", "kWh m$^{-2}$ yr$^{-1}$ per nm")
    for q in (.4, .7, 1.1): a.axvline(q, color=EDGE, lw=.6, ls=(0, (2, 2)), zorder=3)
    for q, n in ((.55, "Visible"), (.9, "Near infrared"), (1.8, "Beyond 1.1 µm")): a.text(q, 3.36, n, ha="center", va="center", fontsize=7.2, color=INK2)
    lab = lambda t, k, xx, xy, col: a.annotate(t, (xx, s[k][(x - xx).abs().idxmin()]), xy, color=col, fontweight="bold", va="center", arrowprops=dict(arrowstyle="-", color=col, lw=.8, shrinkA=2, shrinkB=1, relpos=(0, .5)), zorder=6)
    lab("Incident light", "poa", 1.04, (1.24, 2.05), INK2); lab("Useful heat", "heat", 1.03, (1.24, 1.6), HEAT); lab("Silicon electricity", "pv", 1.03, (1.24, 1.15), PV); a = ax[1]
    for k, col, n in (("poa", SUN, "Incident light"), ("heat", HEAT, "Useful heat"), ("pv", PV, "Silicon electricity")):
        y = np.r_[0, np.cumsum((s[k].values[1:] + s[k].values[:-1]) / 2 * np.diff(x))]; a.plot(x, 100 * y / y[-1], color=col, lw=1.8, label=n, ls=(0, (3, 1.6)) if k == "poa" else "-")
    a.set(xlim=(.3, 2.5), ylim=(0, 102), xlabel="Wavelength (µm)", xticks=(.5, 1, 1.5, 2, 2.5)); title(a, "b", "Cumulative share", "% of each annual total"); a.legend(loc="lower right"); save(fig, "spectra")
    # valor marginal, con ampliación del tramo negativo
    fig, a = plt.subplots(figsize=(5.4, 3.0), layout="constrained"); ls = m["lambda_star"] / 1000; p = s.pv_marginal
    a.axvspan(ls, 2.8, color="#f5f6f8", lw=0, zorder=0); a.axhline(0, color=INK2, lw=.8); a.plot([ls, ls], [-.04, .72], color=INK2, lw=.8, ls=(0, (2, 2)))
    a.fill_between(x, p, 0, where=p > 0, color=PV, alpha=.14, lw=0); a.plot(x, s.heat_eff, color=HEAT, lw=1.9); a.plot(x, p, color=PV, lw=1.9)
    a.set(xlim=(.3, 2.8), ylim=(-.045, .74), xlabel="Wavelength (µm)", xticks=(.4, .7, 1, 1.5, 2, 2.5)); a.set_title("Output per unit of light (W W$^{-1}$)", color=INK2, fontsize=7.6)
    a.text(.42, .69, "Useful heat", color=HEAT, fontweight="bold"); a.text(.40, .31, "Silicon\nelectricity", color=PV, fontweight="bold", va="center"); a.text(ls + .03, .70, f"$\\lambda^*$ = {ls:.2f} µm", color=INK, va="center")
    b = a.inset_axes([.44, .23, .31, .28]); q = x >= 1.1; b.axhline(0, color=INK2, lw=.7); b.fill_between(x[q], p[q], 0, where=p[q] < 0, color=PV, alpha=.18, lw=0); b.plot(x[q], p[q], color=PV, lw=1.5); b.set(xlim=(1.1, 2.8), ylim=(-.021, .012), xticks=(1.5, 2, 2.5), yticks=(-.02, -.01, 0, .01)); b.tick_params(labelsize=6.5); b.set_facecolor("white")
    b.set_title("Detail: electricity is lost beyond $\\lambda^*$", fontsize=7, color=INK2, pad=4); save(fig, "marginal")
    # bandas mensuales y ciclo de salida
    mb = pd.read_csv(r / "month_bands.csv", index_col=0); q = pd.DataFrame({"Ultraviolet, 0.3–0.4 µm": mb["300-400"], "Visible, 0.4–0.7": mb["400-700"], "Near infrared, 0.7–1.1": mb["700-900"] + mb["900-1100"], "Beyond, 1.1–4.0": mb["1100-1400"] + mb["1400-2500"] + mb["2500-4000"]}); mt = pd.read_csv(r / "months.csv", index_col=0)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.95), layout="constrained"); a = ax[0]; bot = 0
    for n, col in zip(q, BANDS): a.bar(q.index, q[n], .7, bottom=bot, color=col, edgecolor="white", linewidth=.9, label=n); bot = bot + q[n]
    a.set(xticks=range(1, 13), xticklabels=MONTHS, ylim=(0, 215)); a.tick_params(length=0); title(a, "a", "Horizontal irradiation by band", "kWh m$^{-2}$ per month"); a.legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, -.09), columnspacing=1.4, handlelength=.9, handleheight=.9); a = ax[1]; a.axhline(100, color=INK2, lw=.7)
    for k, col, n in (("poa", SUN, "Incident light, tilted plane"), ("heat", HEAT, "Useful heat"), ("pv", PV, "Silicon electricity")): a.plot(mt.index, 100 * mt[k] / mt[k].mean(), color=col, lw=1.8, ls=(0, (3, 1.6)) if k == "poa" else "-", label=n)
    a.set(xticks=range(1, 13), xticklabels=MONTHS); a.tick_params(length=0); title(a, "b", "Seasonal cycle", "% of the monthly mean"); a.legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, -.09), columnspacing=1.4); save(fig, "seasonal")
    # nube
    p = pd.read_csv(r / "par_classes.csv"); t = pd.read_csv(r / "technology.csv"); fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), layout="constrained"); cl = ["<0.3\novercast", "0.3–0.6", "0.6–0.9", ">0.9\nclear"]; k4 = np.arange(4); mk = dict(ms=5.5, mec="white", mew=.9, lw=1.8)
    a = ax[0]
    for k, col, n, h, dy in (("ceres", INK, "CERES", "o", 0), ("free", "#0f8f83", "Cloud model, before correction", "s", 0), ("clear", "#b0772a", "Clear-sky shape", "^", 0)): a.plot(k4, 100 * p[k], color=col, marker=h, label=n, **mk)
    a.set(ylim=(43.6, 53.2)); title(a, "a", "Visible share of the energy", "% in 400–700 nm"); a.legend(loc="upper right"); a = ax[1]; a.axhline(1, color=INK2, lw=.8)
    for tech, col, n, h in (("g175", "#38286f", "1.75 eV", "v"), ("g160", "#6f5cc0", "1.60 eV", "D"), ("g145", "#a99be0", "1.45 eV", "^"), ("cSi", PV, "Silicon (measured)", "o")):
        z = t.set_index("tech").loc[tech]; a.plot(k4, [z[f"kc{i}"] for i in range(4)], color=col, marker=h, label=n, **mk)
    a.set(ylim=(.99, 1.21)); title(a, "b", "Spectral factor by absorber", "1 = same yield as under AM1.5G"); a.legend(loc="upper right")
    for a in ax: a.set(xticks=k4, xlim=(-.25, 3.25), xlabel="Clear-sky index"); a.set_xticklabels(cl); a.tick_params(length=0)
    save(fig, "cloud")
    # reparto
    d = pd.read_csv(r / "allocation.csv"); e = d[~d["empty"]]; fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.75), layout="constrained"); a = ax[0]; W = d.w.max(); a.set_facecolor("#fdeee7")
    a.fill_between(e.w, e.lo / 1000, e.hi / 1000, color="#cfdff5", lw=0); a.plot(e.w, e.lo / 1000, color=PV, lw=1.8); a.plot(e.w, e.hi / 1000, color=PV, lw=1.8); a.set(ylim=(.3, 1.4), xlim=(0, W), yticks=(.4, .6, .8, 1, 1.2, 1.4)); a.grid(False); title(a, "a", "Where each wavelength goes", "wavelength, µm")
    a.text(.05, .74, "To the cell", color=PV, fontweight="bold"); a.text(.05, 1.26, "To the collector", color=HEAT, fontweight="bold"); a.text(.44, .52, "To the collector", color=HEAT, fontweight="bold", ha="center"); a = ax[1]
    a.plot(d.w, 100 * d.heat, color=HEAT, lw=1.8); a.plot(d.w, 100 * d.pv, color=PV, lw=1.8); a.set(ylim=(-3, 112), xlim=(0, W), yticks=(0, 25, 50, 75, 100)); title(a, "b", "Output of each device", "% of its output with the full spectrum"); a.text(.03, 90, "Electricity", color=PV, fontweight="bold"); a.text(.57, 90, "Heat", color=HEAT, fontweight="bold", ha="right")
    for a in ax: a.set_xlabel("Value of heat relative to electricity, $w$")
    save(fig, "allocation")
    # validación en suelo (NREL/NLR SRRL WISER, Golden, CO, 2023)
    if (r / "ground_clearness.csv").exists() and (r / "ground_validation.json").exists():
        gc = pd.read_csv(r / "ground_clearness.csv"); gv = json.loads((r / "ground_validation.json").read_text())["technologies"]
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.85), layout="constrained")
        a = ax[0]; k4 = np.arange(4); cl = ["<0.3\novercast", "0.3–0.6", "0.6–0.9", ">0.9\nclear"]; mk = dict(ms=5.5, mec="white", mew=.9, lw=1.8)
        for col_k, col, n, h in (("vis_wiser", "#7a2e4a", "WISER (ground)", "D"), ("vis_ceres", INK, "CERES", "o"), ("vis_loc_free", "#0f8f83", "Cloud model, uncorrected", "s"), ("vis_loc_clr", "#b0772a", "Clear-sky shape", "^")):
            a.plot(k4, 100 * gc[col_k], color=col, marker=h, label=n, **mk)
        a.set(xticks=k4, xlim=(-.25, 3.25), ylim=(41.5, 52.5), xlabel="Clear-sky index"); a.set_xticklabels(cl); a.tick_params(length=0)
        title(a, "a", "Visible share in Golden, CO", "% of the total irradiance"); a.legend(loc="upper right")
        a = ax[1]; techs = ["cSi", "g115", "g145", "g160", "g175"]; tl = ["c-Si", "1.15 eV", "1.45 eV", "1.60 eV", "1.75 eV"]; k5 = np.arange(5)
        a.axhline(1, color=INK2, lw=.8)
        for key, col, n, h in (("wiser", "#7a2e4a", "WISER (ground)", "D"), ("pow_proj", PV, "Model, corrected to CERES", "o"), ("pow_free", "#0f8f83", "Model, uncorrected", "s"), ("pow_clr", "#b0772a", "Clear-sky shape", "^")):
            y = np.array([gv[t]["full"][key] for t in techs])
            if key != "wiser":   # intervalo de la diferencia con la medición, alrededor de cada punto
                c = np.array([gv[t]["full"]["bootstrap"][f"{key}_diff"] for t in techs]) + np.array([[gv[t]["full"]["wiser"]] for t in techs]); dx = {"pow_proj": .09, "pow_free": 0, "pow_clr": -.09}[key]
                a.vlines(k5 + dx, c[:, 0], c[:, 1], color=col, lw=1.1, alpha=.55)
            a.plot(k5 + (0 if key == "wiser" else dx), y, color=col, marker=h, label=n, **mk)
        a.set(xticks=k5, xlim=(-.3, 4.3), ylim=(.970, 1.034), xlabel="Absorber"); a.set_xticklabels(tl); a.tick_params(length=0)
        title(a, "b", "Spectral factor over all hours", "1 = same yield as under AM1.5G"); a.legend(loc="upper left")
        save(fig, "ground_validation")


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--results", type=Path, default=HERE / "results"); main(a.parse_args().results)
