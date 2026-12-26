"""ERA5 (Open-Meteo) en ocho ciudades y AERONET Asunción."""
import io, sys, time
from pathlib import Path
import pandas as pd, requests

HERE = Path(__file__).resolve().parent
OUT = HERE / "data"
SITES = {"Asunción": (-25.30, -57.63), "Encarnación": (-27.33, -55.87), "Ciudad del Este": (-25.51, -54.61),
         "Concepción": (-23.41, -57.43), "Pedro Juan Caballero": (-22.55, -55.73), "Pilar": (-26.86, -58.30),
         "Mariscal Estigarribia": (-22.04, -60.62), "Bahía Negra": (-20.23, -58.17)}


def get(url, **p):
    for k in range(6):
        q = requests.get(url, params=p, timeout=120)
        if q.ok:
            return q
        print(url[:50], q.status_code, q.text[:150], flush=True); time.sleep(15 * (k + 1))
    raise RuntimeError(url)


def era5(_):
    fr = []
    for n, (la, lo) in SITES.items():
        j = get("https://archive-api.open-meteo.com/v1/archive", latitude=la, longitude=lo, start_date="2001-01-01",
                end_date="2024-12-31", daily="shortwave_radiation_sum", models="era5", timezone="GMT").json()
        fr.append(pd.DataFrame({"site": n, "lat": la, "lon": lo, "date": j["daily"]["time"],
                                "ghi_kwh": [None if v is None else v / 3.6 for v in j["daily"]["shortwave_radiation_sum"]]}))
        print("ERA5", n, flush=True); time.sleep(62)
    pd.concat(fr).to_csv(OUT / "era5_sites_daily.csv.gz", index=False)


def aeronet(_):
    t = get("https://aeronet.gsfc.nasa.gov/cgi-bin/print_web_data_v3", site="Asuncion_Airport", year=2000, month=1, day=1,
            year2=2026, month2=12, day2=1, AOD15=1, AVG=10, if_no_html=1).text
    d = pd.read_csv(io.StringIO("\n".join(t.splitlines()[5:])), usecols=[1, 2, 19, 27]); d.columns = ["d", "t", "aod500", "pw"]
    d["time"] = pd.to_datetime(d.d + " " + d.t, format="%d:%m:%Y %H:%M:%S").dt.floor("h"); d = d[(d.aod500 > -900) & (d.pw > -900)]
    o = d.groupby("time").agg(aod500=("aod500", "mean"), pw=("pw", "mean"), n=("pw", "size"))
    o.to_csv(OUT / "aeronet_asuncion_hourly.csv", float_format="%.5f"); print("AERONET", len(o), flush=True)


if __name__ == "__main__":
    {"era5": era5, "aeronet": aeronet}[sys.argv[1]](None)
