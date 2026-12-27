"""Pronósticos del INA como insumo y combinación ponderada por acierto verificado.

Tres pronósticos de Formosa por horizonte k:
  P  "propio": nuestro modelo (alturas + lluvias)                    -> columna F+k del historial
  D  "con trayectoria INA": nuestro modelo + Pilcomayo y Corrientes futuros según el INA -> D+k
  I  "INA": pronóstico oficial del INA para Formosa, ajustado a la última lectura          -> I+k

El combinado pondera cada uno por la inversa de su error cuadrático medio verificado en ese
horizonte. Con pocos casos verificados los pesos se acercan a partes iguales (prior con N0 casos
ficticios de error típico (0,02·k m)²) y se van separando a medida que se acumula historial.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import modelo as M

FUENTES = {"F": "propio", "D": "con_ina", "I": "ina"}
N0 = 10  # peso del prior, en casos


def _a_diario(tiempos, valores):
    t = (pd.to_datetime(tiempos, utc=True).tz_localize(None) - pd.Timedelta(hours=3)).normalize()
    s = pd.Series(valores, index=t, dtype=float).groupby(level=0).mean().sort_index()
    return s.asfreq("D").interpolate()


def _serie_ina(var):
    """Valor central del pronóstico del INA por día local (UTC−3), interpolado a diario."""
    path = M.DATA / f"ina_pronostico_{var}.json"
    if not path.exists():
        return pd.Series(dtype=float)
    d = json.load(open(path))
    rows = [x for x in d["series"][0]["pronosticos"] if x.get("qualifier") in ("main", "medio", None)]
    if not rows:
        return pd.Series(dtype=float)
    return _a_diario([x["timestart"] for x in rows], [x["valor"] for x in rows])


MAX_DIAS_INA = 3  # antigüedad máxima de una corrida anterior del INA para usarla de respaldo
INA_USADO = {}     # emisión del INA usada para cada escala (None: ninguna cubre hoy)


def _series_archivadas(var, hoy):
    """Corridas anteriores del INA (salida/ina_archivo) que cubren hoy, de la más nueva a la más vieja."""
    for f in sorted((Path(__file__).parent / "salida" / "ina_archivo").glob(f"{var}_*.json"), reverse=True):
        d = json.loads(f.read_text())
        emit = pd.Timestamp(d["emitido"]).tz_localize(None)
        if hoy - emit.normalize() > pd.Timedelta(days=MAX_DIAS_INA):
            break
        rows = [x for x in d["pronosticos"] if x.get("q") in ("main", "medio", None)]
        if not rows:
            continue
        s = _a_diario([x["t"] for x in rows], [x["v"] for x in rows])
        if hoy in s.index:
            yield d["emitido"], s


def trayectoria_ina(var, hoy, obs_hoy):
    """Pronóstico del INA desde mañana, desplazado para que hoy coincida con lo observado.
    Si la última corrida no cubre hoy (el 22/12/2026 el INA publicó una que empezaba al día
    siguiente) se usa la anterior archivada, de hasta MAX_DIAS_INA días. Si ninguna lo cubre, se
    devuelve vacía (no se extrapola)."""
    s = _serie_ina(var)
    INA_USADO[var] = "última corrida"
    if hoy not in s.index:
        INA_USADO[var], s = next(_series_archivadas(var, hoy), (None, pd.Series(dtype=float)))
        print(f"INA {var}: la última corrida no cubre hoy; se usa {INA_USADO[var] or 'ninguna'}")
        if INA_USADO[var] is None:
            return s
    s = s - s[hoy] + obs_hoy
    return s[s.index > hoy]


def con_trayectoria(df, eq, x_hoy, hoy, cols, trayP, trayC, k):
    """Pronóstico 'D' para el horizonte k, o None si el INA no cubre t+k."""
    f = hoy + pd.Timedelta(days=k)
    if f not in trayP.index or f not in trayC.index:
        return None
    fut = pd.DataFrame({"P_k": [trayP[f]], "C_k": [trayC[f]],
                        "P_media": [trayP[(trayP.index > hoy) & (trayP.index <= f)].mean()]}, index=[hoy])
    _, lin, gbm = M.entrenar_fut(df, cols, k)
    X = x_hoy.join(M.variables_futuro(df.loc[[hoy]], eq, fut))
    c, _, _ = M.predecir((lin, gbm), X)
    return float(df.F[hoy] + c[0])


# Los pesos se calculan solo con errores del modelo vigente. Las corridas del 17 al 21/12/2026 salieron
# con versiones que ya no existen (sin Concepción o sin Pilar, y con otra lluvia futura) y le cargaban al
# modelo propio errores que ya no comete. historial_rehecho.csv tiene esas mismas fechas rehechas con el
# código vigente y lo que se sabía cada día: alturas, lluvia pronosticada e INA archivados (el 17 y el
# 18/12 todavía no se archivaba la lluvia pronosticada y se usó la que cayó). Si cambia el modelo, hay que
# rehacerlo.
REHECHO = Path(__file__).parent / "salida" / "historial_rehecho.csv"


def historial_vigente(hist):
    """hist con las corridas de versiones anteriores reemplazadas por las rehechas con la vigente."""
    if not REHECHO.exists():
        return hist
    r = pd.read_csv(REHECHO)
    return pd.concat([r, hist[~hist.ultimo_dato.isin(r.ultimo_dato)]] if len(hist) else [r], ignore_index=True)


def verificar(hist, F_obs):
    """Errores (pronóstico − observado) por fuente y horizonte, con lo que ya ocurrió."""
    filas = []
    for _, r in hist.iterrows():
        d0 = pd.Timestamp(r["ultimo_dato"])
        for k in M.HORIZONTES:
            obs = F_obs.get(d0 + pd.Timedelta(days=k))
            if obs is None or pd.isna(obs):
                continue
            for pref in FUENTES:
                col = f"{pref}+{k}"
                if col in r and pd.notna(r[col]):
                    filas.append({"k": k, "fuente": pref, "err": float(r[col]) - float(obs),
                                  "emitido": r["ultimo_dato"]})
    return pd.DataFrame(filas, columns=["k", "fuente", "err", "emitido"])


def pesos(errores, k, disponibles):
    m0 = (0.02 * k) ** 2
    w = {}
    for pref in disponibles:
        e = errores[(errores.k == k) & (errores.fuente == pref)].err if len(errores) else pd.Series(dtype=float)
        mse = (float((e ** 2).sum()) + N0 * m0) / (len(e) + N0)
        w[pref] = 1.0 / mse
    tot = sum(w.values())
    return {p: v / tot for p, v in w.items()}


def resumen_acierto(errores):
    if not len(errores):
        return []
    g = errores.groupby(["k", "fuente"]).err
    t = pd.DataFrame({"n": g.size(), "rmse_cm": g.apply(lambda e: np.sqrt((e ** 2).mean()) * 100),
                      "sesgo_cm": g.mean() * 100}).round(1).reset_index()
    t["fuente"] = t.fuente.map(FUENTES)
    return t.to_dict("records")
