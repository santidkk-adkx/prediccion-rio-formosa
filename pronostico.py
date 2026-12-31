"""Genera el pronóstico a 14 días para Puerto Formosa.

Uso: python3 pronostico.py [--sin-descarga]
Salidas: salida/pronostico.json, salida/pronostico.png, salida/index.html,
         salida/historial.csv (una fila por día de dato, para seguir el acierto),
         salida/rangos_archivo.csv (rango y probabilidades de cada corrida, ver rangos.py)
"""
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import modelo as M

BASE = Path(__file__).parent
SALIDA = BASE / "salida"
COLS_BASE = M.COLS_ALTURAS + M.COLS_LLUVIA_PASADA + M.COLS_LLUVIA_FUTURA
COLS = COLS_BASE + M.COLS_ASUNCION  # con Asunción; si falta su lectura, ver con_asuncion()


# Bandas: error de validación (real − pronóstico) de los N_SIMILARES casos del pasado más
# parecidos al de hoy, medidos por el desfase con el equilibrio (cuánto le falta subir a Formosa
# para alcanzar a Pilcomayo y Corrientes) y la subida de los últimos 3 días. Si hoy se aleja de
# todo lo visto (como en esta crecida, con desfase récord), la banda se ensancha en proporción a
# esa distancia. Probado dejando afuera cada año: con desfase > 1 m la banda 10-90 cubrió 74-85 %
# de los casos, contra 41-52 % de la banda anterior (cuantiles fijos de todas las crecidas).
# El ensanche tiene tope: en el pasado, el 99 % de los casos de aguas altas quedó por debajo de
# 2 (el máximo, 2,3, en diciembre de 2015); más allá no está comprobado y la banda se volvería
# inútil (en diciembre de 2026, con desfase récord, sin tope daba 3,6).
TAUS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
N_SIMILARES = 60
ALFA = 1.0  # ensanche por unidad de distancia por encima de la típica
FACTOR_MAX = 2.0


# Años de prueba de la validación, que también calibra la banda: solo los de la serie del INA. Los
# modelos de cada año de prueba se entrenan con todos los demás, incluida la historia 1988-2005
# (M.USAR_HISTORIA), pero sus errores no entran en la banda: con ellos, la banda de hoy salía más
# angosta y en las crecidas más parecidas a esta (2015-16 y 2023) el río quedó por encima del p90
# a 14 días el 18 % de las veces (debería ser 10 %). Con solo 2006-2025, 2 %.
AÑOS_VALIDACION = list(range(2006, 2026))


def con_asuncion(df, hoy):
    """Decide si el modelo de hoy usa Asunción observada y con qué lectura. Usa la de hoy; si
    todavía no está, la de ayer, y entonces desplaza toda la serie un día (el modelo se entrena
    y valida igual que se usa: con A(t-1); en la validación 2006-2025 conserva ~la mitad de la
    mejora). Si tampoco está la de ayer (o faltan las de 1, 3 y 7 días antes, para las
    variaciones), sigue sin Asunción. Cambia df (columna A) y devuelve (columnas, estado)."""
    if "A" not in df:
        return COLS_BASE, {"usada": False, "motivo": "sin serie de Asunción"}
    a = df.A
    for retraso in (0, 1):
        dia = hoy - pd.Timedelta(days=retraso)
        dias = [dia - pd.Timedelta(days=n) for n in (0, 1, 3, 7)]
        if all(d in a.index and pd.notna(a[d]) for d in dias):
            if retraso:
                df["A"] = a.shift(retraso)
            return COLS, {"usada": True, "fecha_lectura": dia.date().isoformat(),
                          "altura": float(a[dia]), "retraso_dias": retraso}
    ult = a.last_valid_index()
    df.drop(columns="A", inplace=True)
    return COLS_BASE, {"usada": False, "motivo": "falta la lectura de hoy y de ayer",
                       "ultima_lectura": None if ult is None else ult.date().isoformat()}


def con_concepcion(df, hoy, cols):
    """Igual que con_asuncion() para Concepción (Co): suma la subida de 3 y 7 días si están las
    lecturas de hoy (o de ayer, con la serie desplazada un día) y las de 3 y 7 días antes; si no,
    sigue sin Concepción. Cambia df (columna Co) y devuelve (columnas, estado)."""
    if "Co" not in df:
        return cols, {"usada": False, "motivo": "sin serie de Concepción"}
    c = df.Co
    for retraso in (0, 1):
        dia = hoy - pd.Timedelta(days=retraso)
        dias = [dia - pd.Timedelta(days=n) for n in (0, 3, 7)]
        if all(d in c.index and pd.notna(c[d]) for d in dias):
            if retraso:
                df["Co"] = c.shift(retraso)
            return cols + M.COLS_CONCEPCION, {"usada": True, "fecha_lectura": dia.date().isoformat(),
                                              "altura": float(c[dia]), "retraso_dias": retraso}
    ult = c.last_valid_index()
    df.drop(columns="Co", inplace=True)
    return cols, {"usada": False, "motivo": "falta la lectura de hoy y de ayer",
                  "ultima_lectura": None if ult is None else ult.date().isoformat()}


def con_pilar(df, hoy, cols):
    """Igual que con_asuncion() para Pilar (L): suma su nivel, subidas y desfase si están las
    lecturas de hoy (o de ayer, con la serie desplazada un día) y las de 3 y 7 días antes; si no,
    sigue sin Pilar. Cambia df (columna L) y devuelve (columnas, estado)."""
    if "L" not in df:
        return cols, {"usada": False, "motivo": "sin serie de Pilar"}
    c = df.L
    for retraso in (0, 1):
        dia = hoy - pd.Timedelta(days=retraso)
        dias = [dia - pd.Timedelta(days=n) for n in (0, 3, 7)]
        if all(d in c.index and pd.notna(c[d]) for d in dias):
            if retraso:
                df["L"] = c.shift(retraso)
            return cols + M.COLS_PILAR, {"usada": True, "fecha_lectura": dia.date().isoformat(),
                                         "altura": float(c[dia]), "retraso_dias": retraso}
    ult = c.last_valid_index()
    df.drop(columns="L", inplace=True)
    return cols, {"usada": False, "motivo": "falta la lectura de hoy y de ayer",
                  "ultima_lectura": None if ult is None else ult.date().isoformat()}


def validacion(df, cols=COLS_BASE):
    v = M.validar(df, cols, horizontes=M.HORIZONTES, años=AÑOS_VALIDACION)
    return v, M.resumen_validacion(v[v.k.isin([1, 3, 5, 7, 10, 14])])


def estado_rio(df, eq):
    """Desfase con el equilibrio y subida de Formosa en los últimos 3 días, por fecha."""
    return pd.DataFrame({"des": eq[0] + eq[1] * df.P + eq[2] * df.C - df.F,
                         "dF3": df.F - df.F.shift(3)})


def bandas_similares(v, est, hoy):
    """Por horizonte: cuantiles TAUS del error de los casos similares, ensanchados; y el detalle."""
    from sklearn.neighbors import NearestNeighbors
    v = v.join(est).dropna(subset=["des", "dF3"])
    x0 = est.loc[hoy, ["des", "dF3"]].to_numpy(float)
    out = {}
    for k, g in v.groupby("k"):
        sd = g[["des", "dF3"]].std().to_numpy()
        Z = g[["des", "dF3"]].to_numpy() / sd
        años = g["año"].to_numpy()
        # distancia típica de un caso de aguas altas a sus similares (buscados en otros años)
        alta = ((g.F > 6.5) | (g.P > 6.0) | (g.des > 1.0)).to_numpy()
        dist_alta = []
        for a in np.unique(años[alta]):
            nn = NearestNeighbors(n_neighbors=N_SIMILARES).fit(Z[años != a])
            dist_alta.append(nn.kneighbors(Z[alta & (años == a)])[0].mean(axis=1))
        d0 = float(np.median(np.concatenate(dist_alta)))
        dist, idx = NearestNeighbors(n_neighbors=N_SIMILARES).fit(Z).kneighbors((x0 / sd)[None, :])
        d = float(dist.mean())
        sin_tope = 1 + ALFA * max(0.0, d - d0)
        factor = min(FACTOR_MAX, sin_tope)
        e = (g.real - g.ens).to_numpy()[idx[0]]
        med = np.median(e)
        out[k] = {"q": np.quantile(med + factor * (e - med), TAUS), "factor": round(factor, 2),
                  "factor_sin_tope": round(sin_tope, 2),
                  "distancia": round(d, 3), "distancia_tipica": round(d0, 3),
                  "fechas": g.index[idx[0]]}
    return out


def aplicar_banda(r, q, fuentes):
    """Cuantiles del día alrededor del central. La banda 10-90 cubre además a todas las fuentes
    (si no coinciden entre sí, la incertidumbre es por lo menos esa) y al central."""
    c = r["central"]
    v = c + q
    lo = min(v[1], min(fuentes), c)
    hi = max(v[-2], max(fuentes), c)
    v = np.clip(v, lo, hi)
    v[0], v[1], v[-2], v[-1] = min(c + q[0], lo), lo, hi, max(c + q[-1], hi)
    r["p10"], r["p90"] = round(float(lo), 2), round(float(hi), 2)
    r["cuantiles"] = [round(float(x), 2) for x in v]


def pico(pron):
    """El máximo como rango: fechas en que el central queda a menos de 10 cm de su máximo y
    alturas entre el mayor p10 y el mayor p90. abierto: la meseta llega al último día (el
    máximo podría ser más tarde)."""
    cmax = float(pron.central.max())
    meseta = pron[pron.central >= cmax - 0.10]
    return {"central": round(cmax, 2), "fecha": pron.loc[pron.central.idxmax(), "fecha"],
            "desde": meseta.fecha.iloc[0], "hasta": meseta.fecha.iloc[-1],
            "bajo": round(float(pron.p10.max()), 2), "alto": round(float(pron.p90.max()), 2),
            "abierto": bool(meseta.k.iloc[-1] == pron.k.iloc[-1])}


def pronostico_dia(df, eq, x, x_sin, hoy, cols, trayP, trayC, k):
    """Modelos del horizonte k: cambio pronosticado (conjunto, lineal y boosting), el mismo sin
    lluvia futura, y la altura con la trayectoria del INA (None si no cubre ese día)."""
    import combinar as CB
    _, lin, gbm = M.entrenar(df, cols, k)
    c, cl, cg = M.predecir((lin, gbm), x)
    s, _, _ = M.predecir((lin, gbm), x_sin)
    return c[0], cl[0], cg[0], s[0], CB.con_trayectoria(df, eq, x, hoy, cols, trayP, trayC, k)


def _creibles(a, sid, serie):
    """Filas del archivo de lecturas `a` que pasan el control de M.lectura_dudosa, comparadas en la
    escala de la serie diaria (la diferencia con el INA cambia según la hora)."""
    ok = []
    for f in a.itertuples():
        dia = pd.Timestamp(f.medido_en[:10])
        antes = serie[serie.index < dia]  # sin el día que se controla: su propia lectura no opina
        dif, _ = M.diferencia_escala(sid, antes, {"medidoEn": f.medido_en, "valor": f.valor,
                                                   "variacion": {"h24": f.var_24h}})
        ok.append(not M.lectura_dudosa(sid, antes, dia, f.valor + dif, f.medido_en, f.valor))
    return a[ok]


def lecturas_prefectura(hoy, df, archivo=SALIDA / "lecturas_prefectura.csv"):
    """Última lectura de Prefectura de hoy en cada puerto, tal como se midió y con su hora. Es lo que
    se muestra como altura actual; el modelo parte de "actual", el valor diario del INA (o, si
    todavía no está, la lectura pasada a esa escala). Sin lectura de hoy, o si se aparta demasiado de
    las anteriores (M.lectura_dudosa), el puerto no aparece."""
    if not archivo.exists():
        return {}
    a = pd.read_csv(archivo)
    a = a[a.medido_en.str[:10] == hoy.date().isoformat()].sort_values("medido_en")
    out = {}
    for letra, sid in (("F", 57), ("P", 55), ("C", 19)):
        g = _creibles(a[a.serie == sid], sid, df[letra])
        if len(g):
            u = g.iloc[-1]
            out[letra] = {"medido_en": u.medido_en, "valor": float(u.valor),
                          "var_24h": None if pd.isna(u.var_24h) else float(u.var_24h)}
    return out


def ultima_lectura(hoy, df, dias=3, archivo=SALIDA / "lecturas_prefectura.csv"):
    """Última lectura creíble de Prefectura en Formosa hasta hoy, de hasta `dias` días. De ella, y nunca
    del valor diario del INA, salen los carteles de récord y de defensa (ver familia.estado_hoy)."""
    if not archivo.exists():
        return None
    a = pd.read_csv(archivo)
    d = pd.to_datetime(a.medido_en.str[:10])
    a = a[(a.serie == 57) & (d <= hoy) & (d >= hoy - pd.Timedelta(days=dias))].sort_values("medido_en")
    a = _creibles(a, 57, df.F)
    return None if not len(a) else {"medido_en": a.medido_en.iloc[-1], "valor": float(a.valor.iloc[-1])}


def avisos(hoy, corrida):
    """Problemas con las fuentes y las lecturas de esta corrida, en palabras."""
    import datos
    out = datos.AVISOS + [f"La lectura de {x['puerto']} de {x['medido_en'][:16].replace('T', ' ')} ({x['fuente']}, {x['valor']:.2f} m) se aparta "
           f"demasiado de las anteriores (cabía esperar unos {x['esperable']:.2f} m): no se usó. Verificarla en Prefectura."
           for x in M.LECTURAS_DUDOSAS]
    if hoy.date() < corrida:
        out.append(f"No hay lectura de Formosa de hoy: el pronóstico parte de la del {hoy.date().isoformat()}.")
    out += [f"El valor diario del INA en {x['puerto']} del {x['fecha']} ({x['ina']:.2f} m) no coincide con Prefectura "
            f"({x['lectura']:.2f} m a las {x['medido_en'][11:16]}): se usó la lectura de Prefectura."
            for x in M.INA_DESCARTADOS.values()]
    out += [f"No hay lectura de {M.datos_nombre({'P': 55, 'C': 19}[c])} del {hoy.date().isoformat()}: se repitió la del {f}."
            for c, f in M.ARRASTRADAS.items()]
    return out


def main():
    if "--sin-descarga" not in sys.argv:
        import datos
        datos.DATA.mkdir(exist_ok=True)
        datos.alturas()
        datos.alturas_respaldo()
        datos.pronostico_ina()
        try:
            datos.lluvia_historica()
        except Exception as e:
            print("NASA POWER no respondió, se usan las lluvias guardadas:", e)
        try:
            datos.lluvia_pronostico()
        except Exception as e:
            print("GFS por cuenca del INA no disponible:", e)
        try:
            datos.lluvia_ina_reciente()
        except Exception as e:
            print("lluvia observada del INA no disponible:", e)
        try:
            datos.archivar_lluvia_pronostico()
        except Exception as e:
            print("no se pudo archivar el pronóstico de lluvia:", e)
        try:
            datos.lluvia_smn_wrf()
        except Exception as e:
            print("WRF del SMN no disponible (se sigue con GFS + ECMWF):", e)
        try:
            datos.asuncion()  # el pronóstico solo se archiva; lo observado que trae entra en el modelo
        except Exception as e:
            print("pronóstico de Asunción no disponible (no afecta el pronóstico):", e)
        try:
            datos.asuncion_observada()
        except Exception as e:
            print("altura observada de Asunción (DMH) no disponible:", e)
        try:
            datos.arriba_observada()
        except Exception as e:
            print("Concepción, Vallemí y Pilar (DMH) no disponibles (se sigue con lo guardado o sin ellas):", e)

    SALIDA.mkdir(exist_ok=True)
    df = M.cargar()
    hoy = df.F.last_valid_index()
    # la lluvia de NASA POWER llega con 2-4 días de atraso: M.cargar completa esos días con la
    # lluvia observada por cuenca del INA (ver M.RELLENO_INA); lo que todavía falte hasta hoy
    # (el día de hoy, el Pantanal) se completa con el pronóstico GFS + ECMWF (y WRF del SMN para hoy) y,
    # si tampoco hay, con 0; se avisa en la salida
    M.completar_con_pronostico(df, hoy)
    falta_lluvia = {g: int(df.loc[:hoy, "r_" + g].isna()[::-1].cumprod().sum()) for g in M.GRUPOS_LLUVIA}
    for g in M.GRUPOS_LLUVIA:
        df.loc[df.index > df["r_" + g].last_valid_index(), "r_" + g] = 0.0

    cols, asuncion = con_asuncion(df, hoy)
    print("Asunción observada:", asuncion)
    cols, concepcion = con_concepcion(df, hoy, cols)
    print("Concepción observada:", concepcion)
    cols, pilar = con_pilar(df, hoy, cols)
    print("Pilar observada:", pilar)

    eq, eq_rmse, eq_n = M.ajustar_equilibrio(df)
    X = M.variables(df, eq)
    x = X.loc[[hoy], cols].copy()
    gfs = M.lluvia_futura_gfs(hoy)
    for c, val in gfs.items():
        x[c] = val if not np.isnan(val) else 0.0
    x_sin = x.copy()
    for c in M.COLS_LLUVIA_FUTURA:
        x_sin[c] = 0.0

    v_cv, resumen = validacion(df, cols)
    est = estado_rio(df, eq)
    bandas = bandas_similares(v_cv, est, hoy)

    import combinar as CB
    f0 = float(df.F[hoy])
    trayP = CB.trayectoria_ina("P", hoy, float(df.P[hoy]))
    trayC = CB.trayectoria_ina("C", hoy, float(df.C[hoy]))
    trayF = CB.trayectoria_ina("F", hoy, f0)
    hist = SALIDA / "historial.csv"
    previo = pd.read_csv(hist) if hist.exists() else pd.DataFrame()
    errores = CB.verificar(previo, df.F)  # lo que se publicó, tal como salió
    errores_vigente = CB.verificar(CB.historial_vigente(previo), df.F)  # para los pesos

    dias = M.en_paralelo(pronostico_dia, [(df, eq, x, x_sin, hoy, cols, trayP, trayC, k)
                                          for k in M.HORIZONTES])
    filas, fuentes_k = [], {}
    for k, (c, cl, cg, s, d) in zip(M.HORIZONTES, dias):
        fecha = hoy + pd.Timedelta(days=k)
        propio = f0 + c
        fuentes = {"F": propio}
        if d is not None:
            fuentes["D"] = d
        if fecha in trayF.index:
            fuentes["I"] = float(trayF[fecha])
        w = CB.pesos(errores_vigente, k, list(fuentes))
        comb = sum(w[p] * v for p, v in fuentes.items())
        fuentes_k[k] = fuentes
        filas.append({
            "fecha": fecha.date().isoformat(), "k": k,
            "central": round(comb, 2), "p10": None, "p90": None,
            "propio": round(propio, 2),
            "con_ina": None if d is None else round(d, 2),
            "ina": round(fuentes["I"], 2) if "I" in fuentes else None,
            "pesos": {CB.FUENTES[p]: round(v, 2) for p, v in w.items()},
            "sin_lluvia_futura": round(f0 + s, 2),
            "lineal": round(f0 + cl, 2), "boosting": round(f0 + cg, 2),
        })
    # Más allá del horizonte del INA queda solo el modelo propio: para no cortar la curva se
    # mantiene la diferencia combinado − propio del último día con todas las fuentes; para la
    # banda, las fuentes que faltan se extienden igual (propio + su diferencia de ese día).
    ult_comb = [r for r in filas if len(r["pesos"]) > 1]
    k_ult = ult_comb[-1]["k"] if ult_comb else None
    for r in filas:
        fu = list(fuentes_k[r["k"]].values())
        if k_ult and r["k"] > k_ult:
            base = fuentes_k[k_ult]
            r["central"] = round(r["propio"] + ult_comb[-1]["central"] - ult_comb[-1]["propio"], 2)
            r["pesos"] = {"propio + ajuste INA": 1.0}
            fu = [r["propio"] + val - base["F"] for val in base.values()]
        aplicar_banda(r, bandas[r["k"]]["q"], fu)
    pron = pd.DataFrame(filas)

    ruta_ina = M.DATA / "ina_pronostico_formosa.json"
    if ruta_ina.exists():
        ina = json.load(open(ruta_ina))
        ina_rows = ina["series"][0]["pronosticos"]
        ina_df = (pd.DataFrame(ina_rows).assign(fecha=lambda d: (pd.to_datetime(d.timestart, utc=True)
                  .dt.tz_localize(None) - pd.Timedelta(hours=3)).dt.date.astype(str))
                  .pivot_table(index="fecha", columns="qualifier", values="valor").round(2))
    else:  # el INA no respondió y no hay un pronóstico suyo reciente: queda el modelo propio
        ina, ina_df = {}, pd.DataFrame(index=pd.Index([], name="fecha"))

    def cruce(col, nivel):
        r = pron[pron[col] >= nivel]
        return r.fecha.iloc[0] if len(r) else None

    obs = df.loc[hoy - pd.Timedelta(days=75):hoy, ["F", "P", "C"]].round(2)
    ahora = datetime.now()  # el servidor está en UTC; el día que cuenta es el de Argentina (UTC-3)
    lecturas, ultima = lecturas_prefectura(hoy, df), ultima_lectura(hoy, df)
    dudosas = [x for x in M.LECTURAS_DUDOSAS if x["fuente"] == "Prefectura"]
    if dudosas:
        import datos
        x = dudosas[0]
        raise datos.LecturaLlamativa(f"la lectura de {x['puerto']} de {x['medido_en'][:16].replace('T', ' ')} da "
                                     f"{x['valor']:.2f} m y cabía esperar unos {x['esperable']:.2f} m.")
    avisos_lecturas = avisos(hoy, (ahora - timedelta(hours=3)).date())
    salida = {
        "generado": ahora.isoformat(timespec="minutes"),
        "modelo": M.VERSION,
        "ultimo_dato": hoy.date().isoformat(),
        "actual": {k: float(df.loc[hoy, k]) for k in ("F", "P", "C")},
        "lecturas": lecturas,
        "ultima_lectura": ultima,
        "lecturas_dudosas": M.LECTURAS_DUDOSAS,
        "avisos": avisos_lecturas,
        "asuncion": asuncion,
        "concepcion": concepcion,
        "pilar": pilar,
        "niveles": M.NIVELES,
        "equilibrio": {"a": eq[0], "b": eq[1], "c": eq[2], "rmse": eq_rmse, "n_dias": eq_n,
                       "F_eq_hoy": round(eq[0] + eq[1] * df.P[hoy] + eq[2] * df.C[hoy], 2)},
        "lluvia_gfs_mm": {k: round(v, 1) for k, v in gfs.items()},
        "lluvia_ult7_mm": {g: round(float(df["r_" + g][hoy - pd.Timedelta(days=6):hoy].sum()), 1)
                           for g in M.GRUPOS_LLUVIA},
        "dias_lluvia_completados_con_0": falta_lluvia,
        "lluvia_completada_ina": M.RELLENO_INA,
        "lluvia_completada_pronostico": M.RELLENO_PRONOSTICO,
        "fuente_lluvia_futura": M.FUENTE_LLUVIA_FUTURA,
        "respaldo_prefectura": {M.datos_nombre(k): v for k, v in M.RESPALDO_USADO.items()},
        "cruces": {
            "evacuacion_central": cruce("central", 8.30), "evacuacion_p90": cruce("p90", 8.30),
            "evacuacion_p10": cruce("p10", 8.30),
            "pico_central": float(pron.central.max()), "fecha_pico_central": pron.loc[pron.central.idxmax(), "fecha"],
        },
        "pico": pico(pron),
        "pronostico": pron.astype(object).where(pron.notna(), None).to_dict("records"),
        # el INA puede publicar bandas (lower, upper) que no cubren todos los días: NaN -> null
        "ina": ina_df.reset_index().astype(object).where(lambda d: d.notna(), None).to_dict("records"),
        "ina_emitido": ina.get("forecast_date"),
        "ina_usado": dict(CB.INA_USADO),
        "observado": [{"fecha": i.date().isoformat(), **{k: (None if pd.isna(v) else float(v))
                       for k, v in r.items()}} for i, r in obs.iterrows()],
        "validacion": resumen.reset_index().to_dict("records"),
        "acierto_verificado": CB.resumen_acierto(errores),
        "n_verificados": int(len(errores)),
        "ina_P": [{"fecha": i.date().isoformat(), "v": round(v, 2)} for i, v in trayP.items()],
        "ina_C": [{"fecha": i.date().isoformat(), "v": round(v, 2)} for i, v in trayC.items()],
        "banda": {
            "metodo": (f"error de validación de los {N_SIMILARES} casos del pasado más parecidos a hoy "
                       "(desfase con el equilibrio y subida de 3 días), ensanchado cuando hoy se aleja de lo "
                       f"visto (hasta {FACTOR_MAX:g} veces); la banda 10-90 cubre además al propio, al propio "
                       "con P y C del INA y al INA"),
            "cuantiles": TAUS, "n_similares": N_SIMILARES,
            "desfase_hoy": round(float(est.des[hoy]), 2), "subida_3d_hoy": round(float(est.dF3[hoy]), 2),
            "factor": {str(k): b["factor"] for k, b in bandas.items()},
            "factor_sin_tope": {str(k): b["factor_sin_tope"] for k, b in bandas.items()},
            "factor_max": FACTOR_MAX,
            "episodios": (pd.Series(bandas[7]["fechas"].strftime("%Y-%m")).value_counts()
                          .sort_index().to_dict()),
        },
        "casos_crecida_banda": N_SIMILARES,
    }
    (SALIDA / "pronostico.json").write_text(json.dumps(salida, ensure_ascii=False, indent=1, allow_nan=False))

    fila = {"corrida": salida["generado"], "ultimo_dato": salida["ultimo_dato"], "F_hoy": f0}
    for r in filas:
        fila[f"F+{r['k']}"] = r["propio"]
    for r in filas:
        fila[f"D+{r['k']}"] = r["con_ina"]
    for r in filas:
        fila[f"I+{r['k']}"] = r["ina"]
    for r in filas:
        fila[f"X+{r['k']}"] = r["central"]
    # una fila por fecha de dato: si se corre dos veces con el mismo dato, queda la última corrida
    if len(previo):
        previo = previo[previo.ultimo_dato != salida["ultimo_dato"]]
    pd.concat([previo, pd.DataFrame([fila])], ignore_index=True).to_csv(hist, index=False)

    try:
        import rangos
        rangos.archivar(salida)
    except Exception as e:
        print("no se pudo archivar el rango de la corrida:", e)

    import familia
    import grafico
    grafico.png(salida, SALIDA / "pronostico.png")
    grafico.html(salida, SALIDA / "index.html")
    familia.generar(salida, BASE / "publico")  # página simple para compartir

    print(json.dumps({k: salida[k] for k in ("ultimo_dato", "actual", "equilibrio", "lluvia_gfs_mm",
                                             "lluvia_ult7_mm", "cruces")}, ensure_ascii=False, indent=1))
    print(pron.drop(columns=["pesos"]).to_string(index=False))
    print(pron[["fecha", "pesos"]].to_string(index=False))
    print(ina_df.to_string())
    print(resumen.to_string())
    for t in avisos_lecturas:
        print("AVISO:", t)


if __name__ == "__main__":
    main()
