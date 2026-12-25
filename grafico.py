"""Gráficos del pronóstico: PNG estático y página HTML interactiva."""
import json
from datetime import date

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

AZUL, NARANJA, AQUA, GRIS, TINTA = "#257de0", "#f47230", "#00b894", "#8a8f98", "#1a1817"


def _fecha(s):
    d = date.fromisoformat(s)
    meses = "ene feb mar abr may jun jul ago sep oct nov dic".split()
    return f"{d.day} {meses[d.month - 1]}"


def titular(s):
    pron = s["pronostico"]
    hoy = s["actual"]["F"]
    pk = s.get("pico") or {"central": s["cruces"]["pico_central"], "fecha": s["cruces"]["fecha_pico_central"],
                           "desde": s["cruces"]["fecha_pico_central"], "hasta": s["cruces"]["fecha_pico_central"],
                           "bajo": None, "alto": None, "abierto": False}
    m = lambda v: f"{v:.2f}".replace(".", ",")
    rango = f"{m(pk['bajo'])} a {m(pk['alto'])} m" if pk["bajo"] is not None else f"{m(pk['central'])} m"
    cuando = (f"el {_fecha(pk['fecha'])}" if pk["desde"] == pk["hasta"] else
              f"entre el {_fecha(pk['desde'])} y el {_fecha(pk['hasta'])}") + (" o después" if pk["abierto"] else "")
    ev = s["cruces"]["evacuacion_central"]
    if ev and hoy < 8.30:
        return (f"Formosa superaría la evacuación (8,30 m) hacia el {_fecha(ev)} y seguiría subiendo: "
                f"pico de {rango} {cuando}")
    if pron[-1]["central"] > hoy + 0.05 or pk["central"] > hoy + 0.05:
        return f"Formosa sigue en ascenso: pico de {rango} {cuando}"
    if pron[-1]["central"] < hoy - 0.05:
        return "Formosa empezaría a bajar en las próximas dos semanas"
    return "Formosa se mantendría estable en las próximas dos semanas"


def png(s, path):
    obs = pd.DataFrame(s["observado"]).assign(fecha=lambda d: pd.to_datetime(d.fecha))
    pr = pd.DataFrame(s["pronostico"]).assign(fecha=lambda d: pd.to_datetime(d.fecha))
    ina = pd.DataFrame(s["ina"]).assign(fecha=lambda d: pd.to_datetime(d.fecha))
    lecturas = s.get("lecturas") or {}
    for c, x in lecturas.items():  # hoy se dibuja lo que midió Prefectura, no el valor pasado a la escala del INA
        obs.loc[obs.index[-1], c] = x["valor"]
    lec = lecturas.get("F")
    ult = obs.iloc[-1]
    fig, ax = plt.subplots(figsize=(11, 6), dpi=110)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.fill_between(pr.fecha, pr.p10, pr.p90, color=AZUL, alpha=0.15, lw=0, label="Rango probable (80 %)")
    ax.plot(obs.fecha, obs.P, color=NARANJA, lw=2, label="Pilcomayo (observado)")
    ax.plot(obs.fecha, obs.C, color=AQUA, lw=2, label="Corrientes (observado)")
    ax.plot(obs.fecha, obs.F, color=AZUL, lw=2.4, label="Formosa (observado)")
    xs = [ult.fecha] + list(pr.fecha)
    ax.plot(xs, [ult.F] + list(pr.central), color=AZUL, lw=2.4, ls="--", label="Formosa (pronóstico combinado)")
    ax.plot(xs, [ult.F] + list(pr.propio), color=AZUL, lw=1.1, ls=(0, (2, 2)), alpha=0.7, label="Modelo propio")
    pi = pr.dropna(subset=["ina"])
    if len(pi):
        ax.plot([ult.fecha] + list(pi.fecha), [ult.F] + list(pi.ina), color=GRIS, lw=1.6, ls=":",
                label="INA (ajustado a la lectura de hoy)")
    niveles = [(10.73, "Crecida de 1983: 10,73 m", TINTA, "--"), (11.70, "Defensa: 11,70 m", "#1f5f9e", "--")]
    if ult.F < 8.30:  # por encima, alerta y evacuación ya quedaron atrás
        niveles = [(7.80, "Alerta 7,80 m", "#c98a00", "-"), (8.30, "Evacuación 8,30 m", "#b0413e", "-")] + niveles
    for nivel, nombre, col, ls in niveles:
        ax.axhline(nivel, color=col, lw=1, ls=ls, alpha=0.75)
        ax.text(obs.fecha.iloc[0], nivel + 0.05, nombre + " (Formosa)", fontsize=9, color=TINTA)
    ax.axvline(ult.fecha, color="#999", lw=0.8)
    if lec:
        ax.annotate(f"Prefectura {lec['medido_en'][11:16]}: {lec['valor']:.2f} m".replace(".", ","), (ult.fecha, ult.F),
                    xytext=(-8, 6), textcoords="offset points", ha="right", fontsize=9, color=TINTA)
    ax.text(ult.fecha, ax.get_ylim()[0] + 0.2, " hoy", fontsize=9, color="#666")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    ax.set_ylabel("Altura en la escala de cada puerto (m)")
    ax.set_title(titular(s), loc="left", fontsize=13, fontweight="bold", color=TINTA)
    # leyenda arriba, a la derecha de las etiquetas de los niveles (que van sobre el borde izquierdo)
    ax.legend(loc="upper left", frameon=False, fontsize=9, ncol=2, bbox_to_anchor=(0.25, 1.0))
    fig.text(0.01, 0.01, f"Datos: Prefectura/INA, lluvias NASA POWER, INA, GFS/ECMWF (Open-Meteo, NOAA, ECMWF) y WRF del SMN. Último dato {s['ultimo_dato']}. "
             "Cada puerto tiene su propio cero: las curvas no se comparan en cota.", fontsize=8, color="#666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def html(s, path):
    plantilla = (path.parent.parent / "plantilla.html").read_text()
    datos = json.dumps(s, ensure_ascii=False).replace("</", "<\\/")
    out = plantilla.replace("__TITULAR__", titular(s)).replace("__DATOS__", datos)
    path.write_text(out)
