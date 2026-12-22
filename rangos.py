"""Archivo del rango y las probabilidades de cada corrida, para comprobar después si se cumplen.

salida/rangos_archivo.csv: una fila por corrida y horizonte; no se pisa nada (historial.csv, en
cambio, deja una sola corrida por día y solo los valores centrales).

  corrida, ultimo_dato, F_hoy   hora de la corrida (UTC, igual que en historial.csv) y dato de partida
  modelo, codigo                modelo.VERSION y huella de los archivos de CODIGO
  asuncion, concepcion, pilar   días de atraso de la lectura usada (0 o 1); vacío = no se usó
  k, fecha                      horizonte en días y día pronosticado
  central, propio, con_ina, ina
  q05 ... q95                   cuantiles del día (q10 y q90 son el rango de la página)
  factor                        ensanche de la banda
  prob_7.80, prob_8.30, ...     probabilidad de que ese día el río supere esa altura, con la misma
                                cuenta que la página (familia.prob_superar). La página muestra, para
                                3, 7 y 14 días, la mayor de las diarias hasta ese plazo.

Uso: python3 rangos.py   muestra cuánto se cumplieron hasta ahora
"""
import hashlib
import json
from pathlib import Path

import pandas as pd

BASE = Path(__file__).parent
ARCHIVO = BASE / "salida" / "rangos_archivo.csv"
CODIGO = ("modelo.py", "pronostico.py", "combinar.py", "datos.py")
PLAZOS = (3, 7, 14)


def huella(leer=lambda f: (BASE / f).read_bytes()):
    """Huella del código que hace el pronóstico: cambia aunque nadie actualice modelo.VERSION."""
    h = hashlib.sha256()
    for f in CODIGO:
        h.update(leer(f))
    return h.hexdigest()[:10]


def filas(s, alturas, modelo, codigo):
    """Filas del archivo para una salida de pronostico.py (el contenido de pronostico.json)."""
    from familia import TAUS, prob_superar
    banda = s.get("banda", {})
    taus = banda.get("cuantiles", TAUS)

    def atraso(fuente):
        e = s.get(fuente, {})
        return e.get("retraso_dias") if e.get("usada") else None

    out = []
    for p in s["pronostico"]:
        q = p.get("cuantiles")
        r = {"corrida": s["generado"], "ultimo_dato": s["ultimo_dato"], "F_hoy": s["actual"]["F"],
             "modelo": modelo, "codigo": codigo,
             "asuncion": atraso("asuncion"), "concepcion": atraso("concepcion"),
             "pilar": atraso("pilar"),
             "k": p["k"], "fecha": p["fecha"], "central": p["central"],
             "propio": p.get("propio"), "con_ina": p.get("con_ina"), "ina": p.get("ina")}
        # las primeras corridas (hasta el 19/12/2026) solo tenían p10 y p90
        valores = dict(zip(taus, q)) if q else {0.1: p["p10"], 0.9: p["p90"]}
        for t in TAUS:
            r[f"q{round(t * 100):02d}"] = valores.get(t)
        r["factor"] = banda.get("factor", {}).get(str(p["k"]))
        for h in alturas:
            pr = prob_superar([p], h, p["k"], taus)
            r[f"prob_{h:.2f}"] = None if pr is None else round(pr, 3)
        out.append(r)
    return out


def guardar(nuevas, archivo=ARCHIVO):
    """Agrega filas; si la corrida ya estaba, la reemplaza."""
    df = pd.DataFrame(nuevas)
    if archivo.exists():
        previo = pd.read_csv(archivo, dtype={"codigo": str})
        df = pd.concat([previo[~previo.corrida.isin(df.corrida)], df], ignore_index=True)
    for c in ("asuncion", "concepcion", "pilar"):
        df[c] = df[c].astype("Int64")
    df.sort_values(["corrida", "k"]).to_csv(archivo, index=False)


def archivar(s):
    import modelo as M
    from familia import REFERENCIAS
    alturas = sorted({*M.NIVELES.values(), *(r["altura"] for r in REFERENCIAS if r.get("altura"))})
    guardar(filas(s, alturas, M.VERSION, huella()))


def observado(df):
    """Altura diaria de Formosa: el dato de partida de la última corrida de cada día y, donde
    está, la serie de la última salida (ya con las correcciones del INA)."""
    F = df.sort_values("corrida").groupby("ultimo_dato").F_hoy.last()
    s = json.loads((BASE / "salida" / "pronostico.json").read_text())
    return pd.Series({x["fecha"]: x["F"] for x in s["observado"] if x["F"] is not None}).combine_first(F)


def verificar(df, F):
    """(rango por horizonte, probabilidades por altura y plazo) con lo que ya ocurrió. Usa la última
    corrida de cada día: las tres del día son casi el mismo pronóstico."""
    df = df[df.corrida == df.groupby("ultimo_dato").corrida.transform("max")]
    d = df.assign(real=df.fecha.map(F)).dropna(subset=["real"])
    dentro = d.assign(dentro=d.real.between(d.q10, d.q90), abajo=d.real < d.q10, arriba=d.real > d.q90)
    rango = dentro.groupby("k").agg(n=("real", "size"), dentro=("dentro", "mean"),
                                    por_debajo=("abajo", "mean"), por_encima=("arriba", "mean"))
    out = []
    for col in [c for c in df if c.startswith("prob_")]:
        h = float(col[5:])
        for n in PLAZOS:
            for _, g in df[(df.k <= n) & (df.F_hoy < h)].groupby("corrida"):
                real = g.fecha.map(F)
                # cuenta si ya la superó, o si pasó todo el plazo sin superarla
                if g[col].isna().any() or len(g) < n or not ((real >= h).any() or real.notna().all()):
                    continue
                out.append({"altura": h, "plazo": n, "prob": g[col].max(), "paso": float((real >= h).any())})
    if not out:
        return rango, pd.DataFrame()
    p = pd.DataFrame(out)
    p["brier"] = (p.prob - p.paso) ** 2
    return rango, p.groupby(["altura", "plazo"]).agg(
        n=("paso", "size"), prob_media=("prob", "mean"), paso=("paso", "mean"), brier=("brier", "mean"))


if __name__ == "__main__":
    df = pd.read_csv(ARCHIVO, dtype={"codigo": str})
    rango, prob = verificar(df, observado(df))
    print("Rango 10-90 (debería contener ~80 % de los casos):")
    print(rango.round(2).to_string() if len(rango) else "todavía sin casos")
    print("\nProbabilidad de superar cada altura contra lo que pasó:")
    print(prob.round(3).to_string() if len(prob) else "todavía sin casos con el plazo cumplido")
