"""Experimento: ¿agregar la altura observada de Asunción mejora el pronóstico de Formosa?

Corre la misma validación cruzada del repo (pronostico.validacion: cada año 2006-2025 se
pronostica con un modelo entrenado con todos los demás desde 1988, mismas variables, pesos y
modelos) dos veces: con las variables de siempre (pronostico.COLS) y con esas más las de
Asunción (modelo.COLS_ASUNCION). Compara el error a 1, 3, 7 y 14 días sobre los mismos casos.

Uso: python experimento_asuncion.py [carpeta_salida]   (por defecto ../output)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

import modelo as M
import pronostico as PR

BASE = Path(__file__).parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE.parent / "output"
HORIZ = [1, 3, 7, 14]
ALTA = 7.80  # Formosa > 7,8 m (alerta) en el día en que se emite el pronóstico
# Crecidas: se cuentan los pronósticos cuya fecha de destino (t + k) cae en la ventana
CRECIDAS = {
    "2014": ("2014-04-01", "2014-09-30"),
    "2015-16": ("2015-11-01", "2016-06-30"),
    "2019": ("2019-03-15", "2019-07-31"),
    "2023": ("2023-02-01", "2023-05-31"),
}
COLS_BASE = M.COLS_ALTURAS + M.COLS_LLUVIA_PASADA + M.COLS_LLUVIA_FUTURA
COLS_ASU = COLS_BASE + M.COLS_ASUNCION


def rmse(e):
    return float(np.sqrt(np.mean(np.square(e)))) if len(e) else np.nan


def mae(e):
    return float(np.mean(np.abs(e))) if len(e) else np.nan


def bootstrap_años(g, n=2000, seed=0):
    """IC 90 % de la diferencia de RMSE (con − sin Asunción) remuestreando años completos."""
    rng = np.random.default_rng(seed)
    años = g["año"].unique()
    por_año = {a: (g.loc[g["año"] == a, "e_sin"].to_numpy(), g.loc[g["año"] == a, "e_con"].to_numpy())
               for a in años}
    d = []
    for _ in range(n):
        s = rng.choice(años, len(años))
        es = np.concatenate([por_año[a][0] for a in s])
        ec = np.concatenate([por_año[a][1] for a in s])
        if len(es):
            d.append(rmse(ec) - rmse(es))
    return np.percentile(d, [5, 95])


def tabla(v, grupos):
    filas = []
    for nombre, filtro in grupos.items():
        for k in HORIZ:
            g = v[(v.k == k) & filtro(v)]
            if len(g) == 0:
                continue
            lo, hi = bootstrap_años(g) if g["año"].nunique() > 1 else (np.nan, np.nan)
            filas.append({
                "grupo": nombre, "k": k, "n": len(g), "años": g["año"].nunique(),
                "rmse_persist": rmse(g.real), "rmse_sin": rmse(g.e_sin), "rmse_con": rmse(g.e_con),
                "rmse_con_A_ayer": rmse(g.e_ayer),
                "dif_rmse": rmse(g.e_con) - rmse(g.e_sin),
                "mejora_%": 100 * (1 - rmse(g.e_con) / rmse(g.e_sin)),
                "ic90_dif_lo": lo, "ic90_dif_hi": hi,
                "mae_sin": mae(g.e_sin), "mae_con": mae(g.e_con),
                "sesgo_sin": float(g.e_sin.mean()), "sesgo_con": float(g.e_con.mean()),
                "rmse_lin_sin": rmse(g.real - g.lin_sin), "rmse_lin_con": rmse(g.real - g.lin_con),
                "rmse_gbm_sin": rmse(g.real - g.gbm_sin), "rmse_gbm_con": rmse(g.real - g.gbm_con),
            })
    return pd.DataFrame(filas)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = M.cargar()
    assert "A" in df, "falta historia/asuncion_dmh.csv (correr asuncion_dmh.py)"
    eqA = M.ajustar_equilibrio_AP(df)
    eq, eq_rmse, eq_n = M.ajustar_equilibrio(df)
    print("equilibrio P = %.3f + %.3f·A" % eqA)

    v0 = M.validar(df, COLS_BASE, horizontes=HORIZ, años=PR.AÑOS_VALIDACION)
    v1 = M.validar(df, COLS_ASU, horizontes=HORIZ, años=PR.AÑOS_VALIDACION)
    # Sensibilidad: si en operación solo estuviera la lectura de Asunción del día anterior
    df_ayer = df.copy()
    df_ayer["A"] = df.A.shift(1)
    v2 = M.validar(df_ayer, COLS_ASU, horizontes=HORIZ, años=PR.AÑOS_VALIDACION)
    a = v0.reset_index(names="fecha")
    b = v1.reset_index(names="fecha")
    v = a.merge(b[["fecha", "k", "ens", "lin", "gbm"]], on=["fecha", "k"], suffixes=("_sin", "_con"))
    c2 = v2.reset_index(names="fecha")[["fecha", "k", "ens"]].rename(columns={"ens": "ens_ayer"})
    v = v.merge(c2, on=["fecha", "k"])
    v["e_ayer"] = v.real - v.ens_ayer
    n_perdidos = len(a) - len(v)
    v["e_sin"] = v.real - v.ens_sin
    v["e_con"] = v.real - v.ens_con
    v["destino"] = v.fecha + pd.to_timedelta(v.k, unit="D")
    v = v.join(df[["A"]], on="fecha")
    v.to_csv(OUT / "validacion_predicciones.csv", index=False, float_format="%.4f")

    grupos = {"general": lambda x: np.ones(len(x), bool),
              "aguas altas (F > 7,8 m)": lambda x: x.F > ALTA,
              "aguas altas del repo (F > 6,5 o P > 6,0)": lambda x: (x.F > 6.5) | (x.P > 6.0)}
    for n, (d0, d1) in CRECIDAS.items():
        grupos[f"crecida {n}"] = (lambda d0, d1: lambda x: (x.destino >= d0) & (x.destino <= d1))(d0, d1)
    t = tabla(v, grupos)
    t.to_csv(OUT / "comparacion.csv", index=False, float_format="%.4f")

    # error por año (todas las alturas y aguas altas), para ver si la mejora es pareja
    por_año = (v.assign(alta=v.F > ALTA).groupby(["k", "año"])
               .apply(lambda g: pd.Series({"rmse_sin": rmse(g.e_sin), "rmse_con": rmse(g.e_con), "n": len(g)}),
                      include_groups=False).reset_index())
    por_año.to_csv(OUT / "error_por_año.csv", index=False, float_format="%.4f")

    # importancia lineal: coeficientes estandarizados del Ridge con Asunción (todo el período)
    coefs = {}
    for k in HORIZ:
        _, lin, _ = M.entrenar(df, COLS_ASU, k)
        r = lin[-1]
        coefs[k] = pd.Series(r.coef_, index=COLS_ASU)
    coefs = pd.DataFrame(coefs)
    coefs.to_csv(OUT / "coeficientes_ridge_con_asuncion.csv", float_format="%.4f")

    resumen = {"equilibrio_P_A": {"a": eqA[0], "b": eqA[1]},
               "casos_comparados": int(len(v)), "casos_sin_asuncion_descartados": int(n_perdidos),
               "A_desde": str(df.A.first_valid_index().date()), "A_hasta": str(df.A.last_valid_index().date())}
    (OUT / "resumen_experimento.json").write_text(json.dumps(resumen, indent=1, ensure_ascii=False))
    graficos(df, v, t, por_año, eqA)
    pd.set_option("display.width", 200)
    print(t[["grupo", "k", "n", "rmse_persist", "rmse_sin", "rmse_con", "rmse_con_A_ayer", "mejora_%", "ic90_dif_lo",
             "ic90_dif_hi", "mae_sin", "mae_con"]].round(3).to_string(index=False))
    print(resumen)


def graficos(df, v, t, por_año, eqA):
    # 1) serie de Asunción y relación con Pilcomayo
    a = pd.read_csv(M.ASUNCION_HISTORIA, index_col=0, parse_dates=True).A
    fig, ax = plt.subplots(2, 1, figsize=(11, 7))
    ax[0].plot(a.index, a, lw=0.5, color="tab:blue")
    ax[0].set_title(f"Río Paraguay en Asunción, nivel diario (DMH Paraguay), {a.index.min():%Y}–{a.index.max():%Y}")
    ax[0].set_ylabel("m (escala del puerto)")
    ax[0].grid(alpha=0.3)
    j = df[["A", "P", "F"]].loc["2006":].dropna()
    ax[1].plot(j.index, j.A, lw=0.7, label="Asunción (A)")
    ax[1].plot(j.index, j.P, lw=0.7, label="Pilcomayo (P)")
    ax[1].plot(j.index, j.F, lw=0.7, label="Formosa (F)")
    ax[1].axhline(ALTA, color="r", ls=":", lw=0.8, label="alerta Formosa 7,8 m")
    ax[1].legend(ncol=4, fontsize=8)
    ax[1].set_title("Las tres escalas, 2006–hoy")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "serie_asuncion.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    j = df[["A", "P"]].dropna()
    ax[0].scatter(j.A, j.P, s=1, alpha=0.3)
    x = np.linspace(j.A.min(), j.A.max(), 10)
    ax[0].plot(x, eqA[0] + eqA[1] * x, "r", label=f"equilibrio P = {eqA[0]:.2f} + {eqA[1]:.2f}·A")
    ax[0].set_xlabel("Asunción (m)")
    ax[0].set_ylabel("Pilcomayo (m)")
    ax[0].legend()
    ax[0].grid(alpha=0.3)
    lags = range(-3, 8)
    c = [df.P.diff().corr(df.A.diff().shift(L)) for L in lags]
    ax[1].bar(list(lags), c)
    ax[1].set_xlabel("desfase L (días): correlación de ΔP(t) con ΔA(t−L)")
    ax[1].set_title("¿Cuántos días adelanta Asunción a Pilcomayo?")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "asuncion_vs_pilcomayo.png", dpi=130)
    plt.close(fig)

    # 2) RMSE por horizonte y grupo
    gr = list(t.grupo.unique())
    fig, axs = plt.subplots(2, (len(gr) + 1) // 2, figsize=(15, 7.5))
    for axx, g in zip(axs.flat, gr):
        s = t[t.grupo == g]
        x = np.arange(len(s))
        axx.bar(x - 0.27, 100 * s.rmse_persist, 0.27, label="persistencia", color="0.75")
        axx.bar(x, 100 * s.rmse_sin, 0.27, label="sin Asunción")
        axx.bar(x + 0.27, 100 * s.rmse_con, 0.27, label="con Asunción")
        axx.set_xticks(x, [f"{k} d" for k in s.k])
        axx.set_title(f"{g} (n a 7 d = {int(s[s.k == 7].n.iloc[0]) if (s.k == 7).any() else 0})", fontsize=9)
        axx.set_ylabel("RMSE (cm)")
        axx.grid(alpha=0.3, axis="y")
    for axx in list(axs.flat)[len(gr):]:
        axx.axis("off")
    axs.flat[0].legend(fontsize=8)
    fig.suptitle("Validación dejando afuera cada año (2006–2025): error del pronóstico de Formosa")
    fig.tight_layout()
    fig.savefig(OUT / "rmse_por_horizonte.png", dpi=130)
    plt.close(fig)

    # 3) mejora relativa con IC
    fig, ax = plt.subplots(figsize=(11, 5))
    w = 0.8 / len(gr)
    for i, g in enumerate(gr):
        s = t[t.grupo == g].set_index("k").reindex(HORIZ)
        x = np.arange(len(HORIZ)) + (i - len(gr) / 2 + 0.5) * w
        y = 100 * s["dif_rmse"]
        ax.bar(x, y, w, label=g)
        ax.errorbar(x, y, yerr=[y - 100 * s.ic90_dif_lo, 100 * s.ic90_dif_hi - y], fmt="none", ecolor="k",
                    lw=0.7, capsize=2)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(np.arange(len(HORIZ)), [f"{k} días" for k in HORIZ])
    ax.set_ylabel("RMSE con − sin Asunción (cm)\n(negativo = mejora)")
    ax.set_title("Cambio del error al agregar Asunción (barras: IC 90 % remuestreando años)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUT / "cambio_error.png", dpi=130)
    plt.close(fig)

    # 4) pronósticos a 7 y 14 días en las crecidas
    fig, axs = plt.subplots(len(CRECIDAS), 2, figsize=(14, 3.2 * len(CRECIDAS)))
    for fila, (n, (d0, d1)) in zip(axs, CRECIDAS.items()):
        for axx, k in zip(fila, (7, 14)):
            s = v[(v.k == k) & (v.destino >= d0) & (v.destino <= d1)].set_index("destino").sort_index()
            obs = df.F[d0:d1]
            axx.plot(obs.index, obs, "k", lw=1.5, label="observado")
            axx.plot(s.index, s.F + s.ens_sin, lw=1, label="sin Asunción")
            axx.plot(s.index, s.F + s.ens_con, lw=1, label="con Asunción")
            axx.plot(s.index, s.F, lw=0.7, color="0.6", ls="--", label="persistencia")
            axx.set_title(f"Crecida {n}: pronóstico a {k} días (en la fecha de destino)", fontsize=9)
            axx.xaxis.set_major_formatter(mdates.ConciseDateFormatter(axx.xaxis.get_major_locator()))
            axx.grid(alpha=0.3)
    axs[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "crecidas_7_14_dias.png", dpi=120)
    plt.close(fig)

    # 5) por año
    fig, axs = plt.subplots(1, len(HORIZ), figsize=(16, 4), sharey=False)
    for axx, k in zip(axs, HORIZ):
        s = por_año[por_año.k == k]
        axx.bar(s["año"], 100 * (s.rmse_con - s.rmse_sin),
                color=np.where(s.rmse_con < s.rmse_sin, "tab:green", "tab:red"))
        axx.axhline(0, color="k", lw=0.8)
        axx.set_title(f"{k} días: RMSE con − sin (cm)", fontsize=9)
        axx.tick_params(axis="x", labelsize=7, rotation=90)
        axx.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUT / "cambio_error_por_año.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
