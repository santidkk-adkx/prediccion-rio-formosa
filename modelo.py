"""Modelo de pronóstico del río Paraguay en Puerto Formosa (1 a 14 días).

Idea física
-----------
1. Equilibrio: con caudal sostenido, la altura en Formosa queda fijada por la de
   Puerto Pilcomayo (aguas arriba, ~140 km) y por el remanso del Paraná en
   Corrientes (aguas abajo, ~200 km):   F_eq = a + b·P + c·C
2. Formosa se acerca a ese equilibrio con retraso. El "desfase" (F_eq − F) es la
   variable que más explica cuánto falta subir o bajar.
3. La onda que viene: tendencias de Pilcomayo y Corrientes (1, 3 y 7 días).
4. Lluvias: acumuladas de 3 a 30 días en Formosa, el bajo Pilcomayo, Asunción,
   Jejuí/Manduvirá, Concepción/Apa y el Pantanal, más la lluvia pronosticada
   de los próximos 3 y 7 días (GFS del INA).

Método: un modelo directo por horizonte k (cambio F(t+k) − F(t)), promedio de
una regresión lineal regularizada (Ridge) y gradient boosting. Bandas de
incertidumbre del 80 % a partir de los errores de validación cruzada por años
en aguas altas.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
DATA = Path(__file__).parent / "data"
HORIZONTES = list(range(1, 15))
GRUPOS_LLUVIA = {
    "local": ["formosa", "pilcomayo_bajo"],
    "cercano": ["asuncion", "jejui"],
    "medio": ["concepcion", "apa"],
    "alto": ["pantanal"],
}
# Equivalencia entre grupos de lluvia y cuencas del pronóstico GFS del INA
GFS_GRUPOS = {
    "local": ["margen_der_pilcomayo_bermejo"],
    "cercano": ["chaco_concepcion_asuncion", "jejui", "manduvira_piribebuy"],
}
# Nombre de la versión del modelo, que rangos.py guarda con cada corrida. Cambiarlo en todo cambio que
# altere el pronóstico, el rango o las probabilidades, para no mezclar versiones al medir el acierto.
VERSION = "2026-12-28 escala por ritmo"

NIVELES = {"alerta": 7.80, "evacuacion": 8.30}


# ---------------------------------------------------------------- datos
# Control de las lecturas recientes. El río no salta: en 1433 días con Formosa arriba de 7 m (1989-2026),
# la altura se apartó una sola vez más de 25 cm (26, el 15/4/1998) de la que daba la última lectura más
# el ritmo de los tres días anteriores; en Pilcomayo, el máximo fue 32 cm. Una lectura que se aparta más
# que DESVIO_MAX (m por día transcurrido) suele ser un error de carga, como 12,20 por 10,20, y con ella
# todo el pronóstico sube o baja lo mismo: no se usa y queda en LECTURAS_DUDOSAS, para avisar y mostrarla
# aparte. El límite crece con los días sin lectura; así, si el salto fuera real, se acepta al repetirse.
DESVIO_MAX = {57: 0.25, 55: 0.35, 19: 0.75}

# Primer año fuera de la validación: la crecida en curso empezó en 2026 y sigue en 2027. Ninguno de esos días
# entra en la prueba ni en el entrenamiento de los años de prueba (el modelo del día sí los usa todos).
AÑO_EN_CURSO = 2026
LECTURAS_DUDOSAS = []


def esperable(s, dia):
    """(altura que cabe esperar el día `dia`, días desde la última lectura): la última lectura anterior
    más el ritmo de los tres días previos. None si no hay lecturas en los 10 días anteriores."""
    a = s[(s.index < dia) & (s.index >= dia - pd.Timedelta(days=10))].dropna()
    if not len(a):
        return None
    ult, n = a.index[-1], (dia - a.index[-1]).days
    b = a[a.index <= ult - pd.Timedelta(days=3)]
    ritmo = (a.iloc[-1] - b.iloc[-1]) / (ult - b.index[-1]).days if len(b) else 0.0
    return float(a.iloc[-1] + ritmo * min(n, 2)), n


def lectura_dudosa(sid, s, dia, valor, medido_en=None, leido=None):
    """¿`valor` (en la escala de la serie diaria s) se aparta demasiado de lo esperable para ese día?
    Si es así, la anota en LECTURAS_DUDOSAS con lo que se leyó (`leido`) y su hora."""
    e = esperable(s, dia)
    if e is None or abs(valor - e[0]) <= DESVIO_MAX[sid] * e[1]:
        return False
    x = {"puerto": datos_nombre(sid), "medido_en": medido_en or dia.date().isoformat(),
         "fuente": "Prefectura" if medido_en else "INA",
         "valor": round(float(valor if leido is None else leido), 2), "esperable": round(e[0], 2)}
    if x not in LECTURAS_DUDOSAS:
        LECTURAS_DUDOSAS.append(x)
    return True


# Cuánto puede salirse el valor diario del INA de lo que midió Prefectura ese mismo día (m). Del 19 al 30/12/2026 lo
# máximo fue 2 cm en Formosa, 4 en Pilcomayo y 1 en Corrientes. El 31/12 el INA repitió los 10,68 del día
# anterior con Prefectura en 10,79 en todas las lecturas: el pronóstico arrancó 11 cm abajo.
MARGEN_INA = {57: 0.06, 55: 0.10, 19: 0.10}
INA_DESCARTADOS = {}


def controlar_ina(sid, s, dias=10):
    """Cambia el valor diario del INA de los últimos días por la lectura de Prefectura más cercana a las 18 h,
    pasada a la escala del INA, si queda fuera de todas las lecturas de ese día, tal como se midieron o pasadas a
    esa escala, por más de MARGEN_INA. La altura que se mide en el puerto es la de Prefectura."""
    f = Path(__file__).parent / "salida" / "lecturas_prefectura.csv"
    if not f.exists():
        return s
    a = pd.read_csv(f)
    a = a[a.serie == sid].sort_values("medido_en")
    s = s.copy()
    for dia in s.index[-dias:]:
        op = []
        for x in a[a.medido_en.str[:10] == dia.date().isoformat()].itertuples():
            dif, _ = diferencia_escala(sid, s[s.index < dia], {
                "medidoEn": x.medido_en, "valor": x.valor,
                "variacion": {"h24": x.var_24h, "h48": x.var_48h, "h72": x.var_72h}})
            op.append((abs(int(x.medido_en[11:13]) - HORA_VALOR_INA), x.medido_en, float(x.valor), float(x.valor) + dif))
        if not op:
            continue
        v = [y for o in op for y in o[2:]]
        if min(v) - MARGEN_INA[sid] <= s[dia] <= max(v) + MARGEN_INA[sid]:
            continue
        _, hora, leido, nuevo = min(op)
        INA_DESCARTADOS[(sid, dia.date().isoformat())] = {
            "puerto": datos_nombre(sid), "fecha": dia.date().isoformat(), "ina": round(float(s[dia]), 2),
            "medido_en": hora, "lectura": round(leido, 2), "usado": round(nuevo, 3)}
        s[dia] = round(nuevo, 3)
        if dia == s.index[-1]:  # el valor de partida es una estimación propia: la página lo dice así
            RESPALDO_USADO[sid] = {"medidoEn": hora, "valor": leido, "diferencia_escala_m": round(nuevo - leido, 3),
                                   "pares": 1, "valor_escala_ina": float(s[dia])}
    return s


def _altura(sid):
    d = json.load(open(DATA / f"obs_{sid}.json"))
    # Día hidrológico argentino: UTC−3 fijo (evita los saltos del horario de verano 2007-09)
    t = (pd.to_datetime([x["timestart"] for x in d], utc=True).tz_localize(None)
         - pd.Timedelta(hours=3)).normalize()
    s = pd.Series([x["valor"] for x in d], index=t).groupby(level=0).mean()
    for dia in s.index[-3:]:
        if lectura_dudosa(sid, s, dia, s[dia]):
            s = s.drop(dia)
    s = controlar_ina(sid, s)
    # respaldo: lectura de Prefectura más nueva que el INA (ver datos.alturas_respaldo)
    r = DATA / "respaldo_pna.json"
    if r.exists():
        u = json.load(open(r)).get(str(sid))
        if u:
            dia = pd.Timestamp(u["medidoEn"][:10])
            hora = int(u["medidoEn"][11:13])
            # día que el INA no tiene, o lectura de las 18 h o más tarde del mismo día
            # (el INA carga un valor diario; la lectura de la tarde es más nueva)
            if dia > s.index.max() or (dia == s.index.max() and hora >= 18):
                dif, n = diferencia_escala(sid, s, u)
                v = round(float(u["valor"]) + dif, 3)
                if not lectura_dudosa(sid, s, dia, v, u["medidoEn"], u["valor"]):
                    s.loc[dia] = v
                    RESPALDO_USADO[sid] = {**{k: u[k] for k in ("medidoEn", "valor")},
                                           "diferencia_escala_m": round(dif, 3), "pares": n,
                                           "valor_escala_ina": float(s.loc[dia])}
    return s.sort_index()


HORA_VALOR_INA = 18  # hora argentina a la que se parece el valor diario del INA en Formosa


def diferencia_escala(sid, s, u, max_pares=10):
    """Diferencia entre el valor diario del INA y una lectura de Prefectura (INA − Prefectura).

    Formosa: el valor diario es lo que el río mide cerca de las 18 h, así que falta (o sobra) lo que
    cambia desde la hora de la lectura, al ritmo de las últimas 24 h. En las 31 lecturas del 19 al
    28/12/2026 acierta igual que la mediana de los días anteriores (error de 2 cm), que además quedaba
    vieja al frenarse el río: habría seguido sumando unos 10 cm a la lectura de las 6 h.

    Pilcomayo, Corrientes, o sin variación de 24 h: mediana de la diferencia, a la misma hora, de los
    días en que están los dos. Sale de la variación a 24, 48 y 72 h que publica rioalert y del archivo
    de lecturas de corridas anteriores."""
    hora = u["medidoEn"][11:13]
    v24 = (u.get("variacion") or {}).get("h24")
    if int(sid) == 57 and v24 is not None and pd.notna(v24):
        ritmo = float(np.clip(float(v24), -DESVIO_MAX[57], DESVIO_MAX[57]))
        return ritmo * (HORA_VALOR_INA - int(hora) - int(u["medidoEn"][14:16]) / 60) / 24, 1
    dia = pd.Timestamp(u["medidoEn"][:10])
    lect = {}
    for j, clave in ((0, None), (1, "h24"), (2, "h48"), (3, "h72")):
        var = 0.0 if clave is None else (u.get("variacion") or {}).get(clave)
        if var is not None and pd.notna(var):
            lect[dia - pd.Timedelta(days=j)] = float(u["valor"]) - float(var)
    arch = Path(__file__).parent / "salida" / "lecturas_prefectura.csv"
    if arch.exists():
        a = pd.read_csv(arch, dtype={"serie": str})
        a = a[(a.serie == str(sid)) & (a.medido_en.str[11:13] == hora)]
        for _, f in a.iterrows():
            lect.setdefault(pd.Timestamp(f.medido_en[:10]), float(f.valor))
    pares = sorted((d, s[d] - v) for d, v in lect.items() if d in s.index and pd.notna(s[d]))[-max_pares:]
    if not pares:
        return 0.0, 0
    return float(np.median([x for _, x in pares])), len(pares)


RESPALDO_USADO = {}
ARRASTRADAS = {}  # Pilcomayo o Corrientes sin lectura de hoy: fecha de la última, que se repite


def datos_nombre(sid):
    return {57: "Formosa", 55: "Pilcomayo", 19: "Corrientes"}.get(sid, str(sid))


def _lluvia(nombre):
    p = json.load(open(DATA / f"rain_{nombre}.json"))["properties"]["parameter"]["PRECTOTCORR"]
    s = pd.Series(p, dtype=float)
    s.index = pd.to_datetime(s.index, format="%Y%m%d")
    return s.where(s >= 0)


# Cuencas del INA (lluvia observada areal) equivalentes a cada grupo de puntos de NASA POWER.
# El alto Paraguay (Pantanal) no tiene equivalente en el INA.
INA_GRUPOS = {
    "local": ["margen_der_pilcomayo_bermejo"],
    "cercano": ["chaco_concepcion_asuncion", "jejui", "manduvira_piribebuy"],
    "medio": ["ypane", "aquidaban", "apa"],
}
RELLENO_INA = {}


def _relleno_ina(df):
    """Completa los últimos días que NASA POWER todavía no publicó con la lluvia observada
    por cuenca del INA (primero pluviómetros, después CPC). Para cada grupo y fuente se elige
    el desfase de fecha (−1, 0 o +1 día) que mejor correlaciona con NASA POWER en los meses en
    que hay datos de los dos, y se lleva a la escala de NASA POWER con el cociente de sumas."""
    path = DATA / "lluvia_ina.json"
    RELLENO_INA.clear()
    if not path.exists():
        return df
    ina = json.load(open(path))
    for g, cuencas in INA_GRUPOS.items():
        col = "r_" + g
        ult = df[col].last_valid_index()
        if ult is None:
            continue
        for f in ("campo", "cpc"):
            series = [pd.Series({pd.Timestamp(t): v for t, v in ina.get(c, {}).get(f, [])}, dtype=float)
                      for c in cuencas]
            series = [x for x in series if len(x)]
            if not series:
                continue
            s = pd.concat(series, axis=1).mean(axis=1).where(lambda x: x >= 0)
            mejor = None
            for lag in (-1, 0, 1):
                x = s.shift(lag, freq="D")
                j = pd.concat([df[col], x], axis=1).dropna()
                if len(j) < 30 or j.iloc[:, 1].sum() <= 0:
                    continue
                r = j.corr().iloc[0, 1]
                if mejor is None or r > mejor[1]:
                    esc = float(np.clip(j.iloc[:, 0].sum() / j.iloc[:, 1].sum(), 0.5, 2.0))
                    mejor = (lag, r, esc, x)
            if mejor is None:
                continue
            lag, r, esc, x = mejor
            faltan = df.index[(df.index > ult) & df[col].isna()]
            x = (x * esc).reindex(faltan).dropna()
            if len(x):
                df.loc[x.index, col] = x
                d = RELLENO_INA.setdefault(g, {"desde": str(x.index.min().date()), "dias": 0, "mm": 0.0,
                                                "fuentes": []})
                d["hasta"] = str(x.index.max().date())
                d["dias"] += len(x)
                d["mm"] = round(d["mm"] + float(x.sum()), 1)
                d["fuentes"].append({"fuente": f, "desfase_dias": lag, "escala": round(esc, 2),
                                     "r": round(float(r), 2)})
                ult = x.index.max()
    return df


# Historia 1988-2005. El INA tiene la serie diaria de Formosa recién desde 2006. Enfrente, en
# Puerto Alberdi (Paraguay), la Dirección de Meteorología e Hidrología del Paraguay la mide desde
# junio de 1988: en 435 días comparados (2014-2026), Formosa = Alberdi − 0,03 m (desvío 5 cm; los
# picos de 2014 y 2016 coinciden). historia/historia_1988_2005.csv tiene esa serie (F, y la
# lectura original en "alberdi"), Pilcomayo y Corrientes del INA (P, C) y la lluvia diaria de
# NASA POWER en los 7 puntos. F queda vacía en dos tramos dudosos de Alberdi: 17-29/7/1996
# (escalón de −0,6 m que vuelve solo) y de noviembre de 2000 a 2005 (copia de noviembre de 1999
# y después 0,5 a 1 m más bajo que lo que dan Pilcomayo, Corrientes y Pilar).
# Entrenar también con esos años bajó el error en aguas altas de 11 a 10 cm a 7 días y de 23 a
# 21 cm a 14 días (validación 2006-2025); la banda se sigue calibrando solo con los errores de
# 2006-2025 (ver pronostico.AÑOS_VALIDACION).
HISTORIA = Path(__file__).parent / "historia" / "historia_1988_2005.csv"
USAR_HISTORIA = True
TRAMOS_EXCLUIDOS = [("1996-07-17", "1996-07-29"), ("2000-11-01", "2005-12-31")]


def _historia():
    h = pd.read_csv(HISTORIA, index_col=0, parse_dates=True).asfreq("D")
    df = h[["F", "P", "C"]].interpolate(limit=3, limit_area="inside")  # huecos cortos de lectura
    for a, b in TRAMOS_EXCLUIDOS:
        df.loc[a:b, "F"] = np.nan
    for g, pts in GRUPOS_LLUVIA.items():
        df["r_" + g] = h[["lluvia_" + p for p in pts]].mean(axis=1)
    return df


# Altura diaria OBSERVADA del río Paraguay en el puerto de Asunción (pocos km aguas arriba de
# Pilcomayo; cero ≈ 54,04 m s.n.m. según ANNP/DMH, el modelo no lo necesita). Tres fuentes, la
# última manda donde se superponen:
#   1. historia/asuncion_dmh.csv: serie 1904-2026 de la Dirección de Meteorología e Hidrología del
#      Paraguay (archivo fijo, ver asuncion_dmh.py);
#   2. lo observado que trae cada informe del pronóstico de Asunción (PEISA) archivado en
#      salida/asuncion_archivo/ (misma lectura que la DMH, 0 cm de diferencia en oct-dic 2026);
#   3. salida/asuncion_observada.csv: últimos 15 días de la DMH, que datos.asuncion_observada()
#      agrega en cada corrida.
# Validación 2006-2025 (experimento_asuncion.py): RMSE a 7 días 20,6 -> 19,2 cm en general y
# 10,6 -> 9,5 cm con Formosa > 7,8 m. Si falta la lectura de hoy, pronostico.py usa la de ayer
# (A desplazada un día, 10,1 cm) y, si tampoco está, el modelo sin Asunción.
ASUNCION_HISTORIA = Path(__file__).parent / "historia" / "asuncion_dmh.csv"
ASUNCION_DIARIA = Path(__file__).parent / "salida" / "asuncion_observada.csv"
ASUNCION_PEISA = Path(__file__).parent / "salida" / "asuncion_archivo"
USAR_ASUNCION = True


def _asuncion():
    partes = []
    if ASUNCION_HISTORIA.exists():
        partes.append(pd.read_csv(ASUNCION_HISTORIA, index_col=0, parse_dates=True)["A"])
    for f in sorted(ASUNCION_PEISA.glob("*.json")) if ASUNCION_PEISA.exists() else []:
        try:
            o = json.loads(f.read_text())["observado"]
            partes.append(pd.Series(o["h"], index=pd.to_datetime(o["fecha"]), dtype=float))
        except (KeyError, ValueError):
            continue
    if ASUNCION_DIARIA.exists():
        partes.append(pd.read_csv(ASUNCION_DIARIA, index_col=0, parse_dates=True)["A"])
    if not partes:
        return None
    a = pd.concat(partes).dropna()
    a = a[~a.index.duplicated(keep="last")].sort_index().asfreq("D")
    return a.interpolate(limit=3, limit_area="inside")  # huecos cortos de lectura


# Altura diaria OBSERVADA en Concepción (Paraguay), ~4 días aguas arriba de Asunción y ~7 de
# Formosa: historia/concepcion_dmh.csv (DMH, 1985-2026, ver asuncion_dmh.py) + los últimos 15
# días que datos.arriba_observada() agrega en salida/arriba_observada.csv (con Pilar y Vallemí, que solo
# se archiva). Entran la subida de 3 y 7 días (COLS_CONCEPCION). Validación 2006-2025
# (experimento_concepcion.py), comparando año por año los errores con y sin Concepción: a 7 y 14
# días mejora en general con significancia (p < 0,01; mejora en 14 y 17 de 20 años); en aguas
# altas (7 años) no hay diferencia significativa ni a favor ni en contra.
CONCEPCION_HISTORIA = Path(__file__).parent / "historia" / "concepcion_dmh.csv"
ARRIBA_DIARIA = Path(__file__).parent / "salida" / "arriba_observada.csv"
USAR_CONCEPCION = True


def limpiar_escala(s, tope=0.5):
    """Saca lecturas sueltas que se apartan más de `tope` m de la mediana de 7 días (errores de
    carga como 2,58 -> 4,98 -> 2,6 m) y completa huecos de hasta 3 días."""
    med = s.rolling(7, center=True, min_periods=3).median()
    return s.where((s - med).abs() <= tope).interpolate(limit=3, limit_area="inside")


def _concepcion():
    partes = []
    if CONCEPCION_HISTORIA.exists():
        partes.append(pd.read_csv(CONCEPCION_HISTORIA, index_col=0, parse_dates=True)["Co"])
    if ARRIBA_DIARIA.exists():
        d = pd.read_csv(ARRIBA_DIARIA, index_col=0, parse_dates=True)
        if "Co" in d:
            partes.append(d["Co"])
    if not partes:
        return None
    c = pd.concat(partes).dropna()
    c = c[~c.index.duplicated(keep="last")].sort_index().asfreq("D")
    return limpiar_escala(c)


# Altura diaria OBSERVADA en Pilar (Paraguay), aguas abajo de Formosa: historia/pilar_dmh.csv (DMH,
# 1980-2026, ver asuncion_dmh.py) + los últimos 15 días de salida/arriba_observada.csv. Dice cómo
# está el río debajo de Formosa (remanso y volumen que ya pasó) mucho más cerca que Corrientes.
# Entran el nivel, las subidas de 3 y 7 días y el desfase de Formosa con el equilibrio entre
# Pilcomayo y Pilar (COLS_PILAR). Validación en experimento_pilar.py.
PILAR_HISTORIA = Path(__file__).parent / "historia" / "pilar_dmh.csv"
USAR_PILAR = True


def _pilar():
    partes = []
    if PILAR_HISTORIA.exists():
        partes.append(pd.read_csv(PILAR_HISTORIA, index_col=0, parse_dates=True)["L"])
    if ARRIBA_DIARIA.exists():
        d = pd.read_csv(ARRIBA_DIARIA, index_col=0, parse_dates=True)
        if "L" in d:
            partes.append(d["L"])
    if not partes:
        return None
    p = pd.concat(partes).dropna()
    p = p[~p.index.duplicated(keep="last")].sort_index().asfreq("D")
    return limpiar_escala(p)


def cargar():
    LECTURAS_DUDOSAS.clear()
    INA_DESCARTADOS.clear()
    RESPALDO_USADO.clear()
    df = pd.concat({"F": _altura(57), "P": _altura(55), "C": _altura(19)}, axis=1, sort=True).asfreq("D")
    df = df.interpolate(limit=3, limit_area="inside")  # huecos cortos entre dos lecturas
    # Si falta la última de Formosa, el pronóstico parte del último día que la tiene: repetirla como si
    # fuera la de hoy baja toda la curva lo que el río subió desde entonces. En Pilcomayo y Corrientes sí
    # se repite, hasta 3 días, y se avisa.
    hoy = df.F.last_valid_index()
    ARRASTRADAS.clear()
    for c in ("P", "C"):
        ult = df[c].last_valid_index()
        if ult < hoy:
            df.loc[(df.index > ult) & (df.index <= ult + pd.Timedelta(days=3)), c] = df.loc[ult, c]
            ARRASTRADAS[c] = ult.date().isoformat()
    for g, pts in GRUPOS_LLUVIA.items():
        df["r_" + g] = pd.concat([_lluvia(p) for p in pts], axis=1).mean(axis=1).reindex(df.index)
    df = _relleno_ina(df)
    if USAR_HISTORIA and HISTORIA.exists():
        h = _historia()
        df = pd.concat([h[h.index < df.index.min()], df]).asfreq("D")
    a = _asuncion() if USAR_ASUNCION else None
    if a is not None:
        df["A"] = a.reindex(df.index)
    co = _concepcion() if USAR_CONCEPCION else None
    if co is not None:
        df["Co"] = co.reindex(df.index)
    pi = _pilar() if USAR_PILAR else None
    if pi is not None:
        df["L"] = pi.reindex(df.index)
    return df


FUENTE_LLUVIA_FUTURA = {}
RELLENO_PRONOSTICO = {}


def _leer_pronostico_lluvia(nombre, max_horas):
    """Lee data/<nombre>: ({punto: DataFrame de modelos por fecha}, emitido, fuente) o None si
    no existe o tiene más de `max_horas` horas."""
    path = DATA / nombre
    if not path.exists():
        return None
    d = json.load(open(path))
    emitido = pd.Timestamp(d["emitido"]).tz_convert(None)
    if pd.Timestamp.now(tz="UTC").tz_convert(None) - emitido > pd.Timedelta(hours=max_horas):
        return None
    return ({n: pd.DataFrame({m: v for m, v in p.items() if m != "fecha"},
                             index=pd.to_datetime(p["fecha"]), dtype=float)
             for n, p in d["puntos"].items()}, str(d["emitido"]), d.get("fuente"))


def lluvia_openmeteo(max_horas=30):
    """Lluvia diaria pronosticada por punto: promedio de GFS + ECMWF (Open-Meteo, 16 días; si no
    respondió, los mismos modelos leídos directo de sus datos abiertos) y, en los días que
    cubre (hoy y 2 días más), también del WRF 4 km del SMN.
    Devuelve (DataFrame, emitido, fuentes) o None si no hay ninguno de las últimas
    `max_horas` horas. Si falta GFS + ECMWF, queda solo el WRF (fuentes sin "GFS + ECMWF")."""
    om = _leer_pronostico_lluvia("openmeteo_lluvia.json", max_horas)
    wrf = _leer_pronostico_lluvia("smn_wrf_lluvia.json", max_horas)
    if om is None and wrf is None:
        return None
    fuentes, emitidos, cols = [], [], {}
    if om is not None:
        fuentes.append("GFS + ECMWF: " + (om[2] or "Open-Meteo"))
        emitidos.append(om[1])
    if wrf is not None:
        fuentes.append("WRF SMN")
        emitidos.append(wrf[1])
    puntos = {n for x in (om, wrf) if x is not None for n in x[0]}
    for n in sorted(puntos):
        partes = [x[0][n] for x in (om, wrf) if x is not None and n in x[0]]
        if partes:
            # promedio de los modelos disponibles en cada día (el WRF solo cubre 3 días)
            cols[n] = pd.concat(partes, axis=1).mean(axis=1, skipna=True)
    return pd.DataFrame(cols), " / ".join(emitidos), fuentes


def completar_con_pronostico(df, hoy):
    """Días hasta hoy que siguen sin lluvia medida (hoy, el Pantanal): se completan con la
    lluvia que pronostican GFS y ECMWF para esos días (Open-Meteo, hasta 3 días atrás) y,
    para hoy, también el WRF del SMN."""
    RELLENO_PRONOSTICO.clear()
    om = lluvia_openmeteo()
    if om is None:
        return df
    om = om[0]
    for g, pts in GRUPOS_LLUVIA.items():
        col = "r_" + g
        x = om[[p for p in pts if p in om]].mean(axis=1)
        faltan = df.index[(df.index <= hoy) & df[col].isna() & df.index.isin(x.dropna().index)]
        if len(faltan):
            df.loc[faltan, col] = x[faltan].values
            RELLENO_PRONOSTICO[g] = {"dias": [str(t.date()) for t in faltan], "mm": round(float(x[faltan].sum()), 1)}
    return df


def lluvia_futura_gfs(hoy):
    """Suma de lluvia pronosticada para los próximos 3 y 7 días por grupo.
    Fuente principal: promedio GFS + ECMWF actualizados de Open-Meteo (o, si no respondió, leídos
    directo de sus datos abiertos) en los mismos puntos con que se entrenó el modelo. Respaldo: la serie GFS por cuenca del INA (ojo: guarda para cada
    fecha el valor emitido 5 días antes y cubre solo 5 días)."""
    out = {}
    FUENTE_LLUVIA_FUTURA.clear()
    om = lluvia_openmeteo()
    if om is not None and any(f.startswith("GFS + ECMWF") for f in om[2]):
        om, emitido, fuentes = om
        fuente = next(f for f in fuentes if f.startswith("GFS + ECMWF")).split(": ", 1)[1]
        fuente = ("promedio GFS + ECMWF (Open-Meteo)" if fuente == "Open-Meteo"
                  else ("promedio " if "+" in fuente else "") + fuente)
        if "WRF SMN" in fuentes:
            fuente += " + WRF del SMN en los primeros 3 días"
        FUENTE_LLUVIA_FUTURA.update({"fuente": fuente, "emitido": emitido})
        for grupo in GFS_GRUPOS:
            s = om[[p for p in GRUPOS_LLUVIA[grupo] if p in om]].mean(axis=1)
            for n in (3, 7):
                w = s[(s.index > hoy) & (s.index <= hoy + pd.Timedelta(days=n))]
                out[f"rf{n}_{grupo}"] = float(w.fillna(0).sum()) if len(w) else np.nan
        return out
    FUENTE_LLUVIA_FUTURA["fuente"] = "INA, GFS por cuenca (respaldo)"
    path = DATA / "gfs_areal.json"
    g = json.load(open(path)) if path.exists() else {}
    for grupo, cuencas in GFS_GRUPOS.items():
        series = []
        for c in cuencas:
            s = pd.Series({pd.Timestamp(x[0]): x[1] for x in g.get(c, [])}, dtype=float)
            series.append(s)
        s = pd.concat(series, axis=1).mean(axis=1) if series else pd.Series(dtype=float)
        for n in (3, 7):
            w = s[(s.index > hoy) & (s.index <= hoy + pd.Timedelta(days=n))]
            # si el GFS cubre menos días que la ventana, se completa con 0 (supuesto conservador)
            out[f"rf{n}_{grupo}"] = float(w.sum()) if len(w) else np.nan
    return out


# ---------------------------------------------------------- variables
def variables(df, eq, eqA=None, eqL=None):
    X = pd.DataFrame(index=df.index)
    a, b, c = eq
    X["desfase"] = a + b * df.P + c * df.C - df.F
    X["F"] = df.F
    X["P"] = df.P
    X["C"] = df.C
    for n in (1, 3, 7):
        X[f"dP{n}"] = df.P - df.P.shift(n)
        X[f"dF{n}"] = df.F - df.F.shift(n)
        X[f"dC{n}"] = df.C - df.C.shift(n)
    if "A" in df:
        # Asunción (pocos km aguas arriba de Pilcomayo): nivel, tendencias y desfase de Pilcomayo
        # con el equilibrio P_eq = a + b·A (cuánto le falta subir o bajar a Pilcomayo)
        X["A"] = df.A
        for n in (1, 3, 7):
            X[f"dA{n}"] = df.A - df.A.shift(n)
        eqA = ajustar_equilibrio_AP(df) if eqA is None else eqA
        X["desfase_AP"] = eqA[0] + eqA[1] * df.A - df.P
    if "Co" in df:
        # Concepción (~4 días aguas arriba de Asunción): solo sus subidas (el nivel y la diferencia
        # con Asunción empeoraban en aguas altas, ver experimento_concepcion.py)
        for n in (3, 7):
            X[f"dCo{n}"] = df.Co - df.Co.shift(n)
    if "L" in df:
        # Pilar (aguas abajo de Formosa): nivel, subidas y desfase con F_eq = a + b·P + c·L
        X["L"] = df.L
        for n in (3, 7):
            X[f"dL{n}"] = df.L - df.L.shift(n)
        eqL = ajustar_equilibrio_PL(df) if eqL is None else eqL
        X["desfase_PL"] = eqL[0] + eqL[1] * df.P + eqL[2] * df.L - df.F
    X["dP1_lag1"] = X.dP1.shift(1)
    X["acel_P"] = X.dP1 - X.dP1.shift(3)
    X["desfase_x_dP3"] = X.desfase * X.dP3
    for g in GRUPOS_LLUVIA:
        r = df["r_" + g]
        for n in (3, 7, 15, 30):
            X[f"r{n}_{g}"] = r.rolling(n, min_periods=n - 1).sum()
    # lluvia futura (en entrenamiento: la observada; en operación: el GFS)
    for g in GFS_GRUPOS:
        r = df["r_" + g]
        for n in (3, 7):
            # días t+1 a t+n, los mismos que carga lluvia_futura_gfs en operación (la suma invertida
            # en t+1 ya cubre t+1..t+n; con shift(-n) quedaba corrida n−1 días)
            X[f"rf{n}_{g}"] = r[::-1].rolling(n, min_periods=n).sum()[::-1].shift(-1)
    X["doy_s"] = np.sin(2 * np.pi * df.index.dayofyear / 365.25)
    X["doy_c"] = np.cos(2 * np.pi * df.index.dayofyear / 365.25)
    return X


def ajustar_equilibrio(df):
    d = df[["F", "P", "C"]].diff().rolling(5).mean()
    st = df[(d.F.abs() < 0.02) & (d.P.abs() < 0.02)][["F", "P", "C"]].dropna()
    A = np.c_[np.ones(len(st)), st.P, st.C]
    coef = np.linalg.lstsq(A, st.F, rcond=None)[0]
    return tuple(coef), float((st.F - A @ coef).std()), len(st)


def ajustar_equilibrio_AP(df):
    """Pilcomayo en equilibrio con Asunción, en días estables: P ≈ a + b·A."""
    d = df[["P", "A"]].diff().rolling(5).mean()
    st = df[(d.P.abs() < 0.02) & (d.A.abs() < 0.02)][["P", "A"]].dropna()
    M_ = np.c_[np.ones(len(st)), st.A]
    return tuple(np.linalg.lstsq(M_, st.P, rcond=None)[0])


def ajustar_equilibrio_PL(df):
    """Formosa entre Pilcomayo y Pilar, con todos los días: F ≈ a + b·P + c·L."""
    d = df[["F", "P", "L"]].dropna()
    M_ = np.c_[np.ones(len(d)), d.P, d.L]
    return tuple(np.linalg.lstsq(M_, d.F, rcond=None)[0])


def _modelos():
    lin = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20)))
    gbm = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.04, max_leaf_nodes=15,
                                        min_samples_leaf=40, l2_regularization=1.0, random_state=0)
    return lin, gbm


def _pesos(X):
    # más peso a aguas altas, que es lo que interesa pronosticar bien
    return np.where(X.F > 6.0, 3.0, 1.0) * np.where(X.P > 6.5, 2.0, 1.0)


def entrenar(df, columnas, k, hasta=None):
    base = df if hasta is None else df[df.index <= hasta]
    eq, _, _ = ajustar_equilibrio(base)
    eqA = ajustar_equilibrio_AP(base) if "A" in df else None
    eqL = ajustar_equilibrio_PL(base) if "L" in df else None
    X = variables(df, eq, eqA, eqL)[columnas]
    y = df.F.shift(-k) - df.F
    m = X.notna().all(axis=1) & y.notna()
    if hasta is not None:
        m &= X.index <= hasta - pd.Timedelta(days=k)
    lin, gbm = _modelos()
    w = _pesos(X[m])
    lin.fit(X[m], y[m], ridgecv__sample_weight=w)
    gbm.fit(X[m], y[m], sample_weight=w)
    return eq, lin, gbm


def predecir(modelos, x):
    lin, gbm = modelos
    return 0.5 * lin.predict(x) + 0.5 * gbm.predict(x), lin.predict(x), gbm.predict(x)


def en_paralelo(f, casos):
    """[f(*c) for c in casos], repartido entre los núcleos de la máquina (un proceso por núcleo y un
    hilo en cada uno). El boosting aprovecha mal varios hilos: con 4 tarda la mitad que con 1, no la
    cuarta parte, así que conviene entrenar varios modelos a la vez. Los números son los mismos."""
    return Parallel(n_jobs=-1)(delayed(f)(*c) for c in casos)


# --------------------------------------------------------- validación
def _validar_año(df, columnas, k, yr):
    """Entrena sin el año yr y lo predice a k días. None si ese año no tiene casos."""
    y_all = df.F.shift(-k) - df.F
    test = df.index.year == yr
    train = ~test & (df.index.year < AÑO_EN_CURSO)
    eq, _, _ = ajustar_equilibrio(df[train])
    # el equilibrio Pilcomayo-Asunción también se ajusta sin el año de prueba
    eqA = ajustar_equilibrio_AP(df[train]) if "A" in df else None
    eqL = ajustar_equilibrio_PL(df[train]) if "L" in df else None
    X = variables(df, eq, eqA, eqL)[columnas]
    m = X.notna().all(axis=1) & y_all.notna()
    mt = m & test
    if mt.sum() == 0:
        return None
    lin, gbm = _modelos()
    w = _pesos(X[m & train])
    lin.fit(X[m & train], y_all[m & train], ridgecv__sample_weight=w)
    gbm.fit(X[m & train], y_all[m & train], sample_weight=w)
    p, pl, pg = predecir((lin, gbm), X[mt])
    return pd.DataFrame({"k": k, "año": yr, "real": y_all[mt], "ens": p, "lin": pl,
                         "gbm": pg, "pers": 0.0, "F": df.F[mt], "P": df.P[mt]},
                        index=X.index[mt])


def validar(df, columnas, horizontes=(1, 3, 5, 7, 10, 14), años=None):
    """Validación cruzada por años completos: entrena sin el año y predice ese año."""
    años = años or [a for a in sorted(set(df.index.year)) if a < AÑO_EN_CURSO]
    filas = en_paralelo(_validar_año, [(df, columnas, k, yr) for k in horizontes for yr in años])
    return pd.concat([f for f in filas if f is not None])


def resumen_validacion(v):
    def rmse(a, b):
        return float(np.sqrt(np.mean((a - b) ** 2)))
    out = []
    for k, g in v.groupby("k"):
        alta = g[(g.F > 6.5) | (g.P > 6.0)]
        out.append({"k": k,
                    "rmse_persist": rmse(g.real, g.pers), "rmse_modelo": rmse(g.real, g.ens),
                    "rmse_lin": rmse(g.real, g.lin), "rmse_gbm": rmse(g.real, g.gbm),
                    "alta_persist": rmse(alta.real, alta.pers), "alta_modelo": rmse(alta.real, alta.ens),
                    "alta_n": len(alta)})
    return pd.DataFrame(out).set_index("k").round(3)


# ------------------------------------------- trayectoria futura (INA)
# Para el horizonte k se agregan variables sobre dónde estarán Pilcomayo y Corrientes en t+k.
# Entrenamiento: valores observados (pronóstico perfecto). Operación: pronóstico del INA,
# corregido para que arranque en la última lectura observada.
COLS_FUTURO = ["eq_fut", "dP_fut", "dC_fut", "P_media_fut"]


def futuro_observado(df, k):
    """Valores futuros observados de P y C, alineados en t (para entrenar)."""
    return pd.DataFrame({
        "P_k": df.P.shift(-k), "C_k": df.C.shift(-k),
        "P_media": df.P.rolling(k).mean().shift(-k),
    }, index=df.index)


def variables_futuro(df, eq, fut):
    """fut: DataFrame con P_k, C_k, P_media alineado en t."""
    a, b, c = eq
    return pd.DataFrame({
        "eq_fut": a + b * fut.P_k + c * fut.C_k - df.F,
        "dP_fut": fut.P_k - df.P,
        "dC_fut": fut.C_k - df.C,
        "P_media_fut": fut.P_media - df.P,
    }, index=df.index)


def matriz(df, eq, columnas, k=None, fut=None, eqA=None, eqL=None):
    X = variables(df, eq, eqA, eqL)[columnas]
    if k is not None:
        fut = futuro_observado(df, k) if fut is None else fut
        X = X.join(variables_futuro(df, eq, fut))
    return X


def entrenar_fut(df, columnas, k):
    eq, _, _ = ajustar_equilibrio(df)
    X = matriz(df, eq, columnas, k)
    y = df.F.shift(-k) - df.F
    m = X.notna().all(axis=1) & y.notna()
    lin, gbm = _modelos()
    w = _pesos(X[m])
    lin.fit(X[m], y[m], ridgecv__sample_weight=w)
    gbm.fit(X[m], y[m], sample_weight=w)
    return eq, lin, gbm


def validar_fut(df, columnas, horizontes=(1, 3, 5, 7), ruido_dia=0.0, seed=0):
    """Como validar(), con trayectoria futura. ruido_dia: desvío (m) por día de horizonte que se
    suma a P y C futuros en los años de prueba, para simular un pronóstico imperfecto."""
    rng = np.random.default_rng(seed)
    años = [a for a in sorted(set(df.index.year)) if a < AÑO_EN_CURSO]
    filas = []
    for k in horizontes:
        y_all = df.F.shift(-k) - df.F
        fut_ok = futuro_observado(df, k)
        for yr in años:
            test = df.index.year == yr
            train = ~test & (df.index.year < AÑO_EN_CURSO)
            eq, _, _ = ajustar_equilibrio(df[train])
            eqA = ajustar_equilibrio_AP(df[train]) if "A" in df else None
            eqL = ajustar_equilibrio_PL(df[train]) if "L" in df else None
            X = matriz(df, eq, columnas, k, eqA=eqA, eqL=eqL)
            m = X.notna().all(axis=1) & y_all.notna()
            lin, gbm = _modelos()
            w = _pesos(X[m & train])
            lin.fit(X[m & train], y_all[m & train], ridgecv__sample_weight=w)
            gbm.fit(X[m & train], y_all[m & train], sample_weight=w)
            mt = m & test
            if mt.sum() == 0:
                continue
            fut = fut_ok[mt].copy()
            if ruido_dia:
                e = rng.normal(0, ruido_dia * k, (mt.sum(), 2))
                fut["P_k"] += e[:, 0]
                fut["C_k"] += e[:, 1]
                fut["P_media"] += e[:, 0] / 2
            Xt = variables(df, eq, eqA, eqL)[columnas][mt].join(variables_futuro(df[mt], eq, fut))
            p, pl, pg = predecir((lin, gbm), Xt)
            filas.append(pd.DataFrame({"k": k, "año": yr, "real": y_all[mt], "ens": p, "lin": pl,
                                       "gbm": pg, "pers": 0.0, "F": df.F[mt], "P": df.P[mt]},
                                      index=Xt.index))
    return pd.concat(filas)


COLS_ALTURAS = ["desfase", "F", "P", "C", "dP1", "dP3", "dP7", "dF1", "dF3", "dF7", "dC1", "dC3",
                "dC7", "dP1_lag1", "acel_P", "desfase_x_dP3", "doy_s", "doy_c"]
COLS_LLUVIA_PASADA = [f"r{n}_{g}" for g in GRUPOS_LLUVIA for n in (3, 7, 15, 30)]
COLS_LLUVIA_FUTURA = [f"rf{n}_{g}" for g in GFS_GRUPOS for n in (3, 7)]
COLS_ASUNCION = ["A", "dA1", "dA3", "dA7", "desfase_AP"]
COLS_CONCEPCION = ["dCo3", "dCo7"]
COLS_PILAR = ["L", "dL3", "dL7", "desfase_PL"]
