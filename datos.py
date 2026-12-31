"""Descarga de datos: alturas (INA/Prefectura), lluvia histórica (NASA POWER)
y lluvia pronosticada por cuenca (INA, GFS).

Uso: python3 datos.py            -> actualiza todo en ./data
"""
import json
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

DATA = Path(__file__).parent / "data"
INA = "https://alerta.ina.gob.ar/a5"

# Estaciones de Prefectura en la base del INA (series de altura, var_id 2)
ESTACIONES = {57: "Puerto Formosa", 55: "Puerto Pilcomayo", 19: "Corrientes"}

# Puntos de lluvia (NASA POWER, PRECTOTCORR): local, aguas arriba cercano y alto Paraguay
PUNTOS_LLUVIA = {
    "formosa": (-26.18, -58.18),
    "pilcomayo_bajo": (-25.10, -58.70),
    "asuncion": (-25.30, -57.60),
    "jejui": (-24.30, -56.60),
    "concepcion": (-23.30, -57.10),
    "apa": (-22.20, -56.60),
    "pantanal": (-19.60, -57.50),
}

# Lluvia pronosticada GFS por cuenca en el INA (series areales, fuente 5 = gfs_diario)
GFS_AREAL = {
    "margen_der_pilcomayo_bermejo": 1812,
    "chaco_concepcion_asuncion": 1868,
    "jejui": 1952,
    "manduvira_piribebuy": 1966,
    "ypane": 1938,
    "aquidaban": 1924,
    "apa": 1910,
}

# Lluvia observada por cuenca en el INA (mismas cuencas): pluviómetros ("campo", id GFS + 2)
# y CPC (id GFS − 3). Solo cubre los últimos ~3 meses: se usa para completar los días que
# NASA POWER todavía no publicó (2-3 días de atraso).
INA_LLUVIA_OBS = {n: {"campo": sid + 2, "cpc": sid - 3} for n, sid in GFS_AREAL.items()}


INA_CAIDO = False  # el servidor del INA no contesta: no se le insiste más en esta corrida
AVISOS = []        # fuentes que faltaron en esta descarga y con qué se siguió, para mostrar al final


def get(url, tries=4):
    if INA_CAIDO and url.startswith(INA):
        raise OSError("el INA no responde (ya se intentó en esta corrida)")
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "pronostico-rio/1.0", "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.load(r)
        except Exception as e:  # red inestable: reintento con espera
            if i == tries - 1:
                raise
            time.sleep(5 * (i + 1))


# Copia de las alturas diarias del INA (una columna por serie), que se actualiza en cada corrida: con ella
# el pronóstico sale aunque el servidor del INA no responda.
ARCHIVO_ALTURAS = Path(__file__).parent / "salida" / "alturas_ina.csv"


def alturas():
    global INA_CAIDO
    hoy = (date.today() + timedelta(days=1)).isoformat()
    try:
        bajadas = {}
        for sid in ESTACIONES:
            d = get(f"{INA}/obs/puntual/observaciones?series_id={sid}&tipo=puntual"
                    f"&timestart=2006-01-01&timeend={hoy}&format=json")
            print(f"alturas {ESTACIONES[sid]}: {len(d)} datos, último {d[-1]['timestart'][:10]} = {d[-1]['valor']}")
            bajadas[sid] = d
    except Exception as e:
        if not ARCHIVO_ALTURAS.exists():
            raise
        # un error HTTP es de esa consulta; sin conexión, el resto de los pedidos al INA tampoco va a andar
        INA_CAIDO = not isinstance(e, urllib.error.HTTPError)
        _alturas_guardadas()
        print("alturas del INA no disponibles, se usa la copia guardada:", e)
        return
    for sid, d in bajadas.items():
        (DATA / f"obs_{sid}.json").write_text(json.dumps(d))
    _guardar_alturas(bajadas)


def _guardar_alturas(bajadas):
    """Promedio por día argentino de cada serie, como lo calcula modelo._altura."""
    dias = {}
    for sid, d in bajadas.items():
        for x in d:
            t = datetime.fromisoformat(x["timestart"].replace("Z", "+00:00")).astimezone(timezone(timedelta(hours=-3)))
            dias.setdefault(t.date().isoformat(), {}).setdefault(sid, []).append(float(x["valor"]))
    lineas = ["fecha," + ",".join(str(s) for s in ESTACIONES)]
    for dia in sorted(dias):
        v = dias[dia]
        lineas.append(dia + "," + ",".join(f"{sum(v[s]) / len(v[s]):.4f}".rstrip("0").rstrip(".") if s in v else ""
                                           for s in ESTACIONES))
    ARCHIVO_ALTURAS.write_text("\n".join(lineas) + "\n")


def _alturas_guardadas():
    """Rearma data/obs_*.json con la copia guardada; el día de hoy sale de la lectura de Prefectura."""
    import csv
    with open(ARCHIVO_ALTURAS, newline="") as f:
        filas = list(csv.DictReader(f))
    for sid in ESTACIONES:
        d = [{"timestart": x["fecha"] + "T12:00:00.000Z", "valor": float(x[str(sid)])} for x in filas if x[str(sid)]]
        (DATA / f"obs_{sid}.json").write_text(json.dumps(d))
    AVISOS.append(f"El INA no respondió: las alturas anteriores salen de la copia guardada, hasta el {filas[-1]['fecha']}.")


# Pronósticos oficiales del INA: (calibrado, serie) para Formosa, Pilcomayo y Corrientes
INA_PRONOS = {"F": (312, 3127), "P": (312, 1525), "C": (289, 1540)}
ARCHIVO_INA = Path(__file__).parent / "salida" / "ina_archivo"


def pronostico_ina():
    """Baja la última corrida del INA para las tres escalas y la archiva.

    El INA solo publica la última corrida, así que guardamos cada una en
    salida/ina_archivo/<variable>_<fecha de emisión>.json para poder medir su acierto.
    """
    ARCHIVO_INA.mkdir(parents=True, exist_ok=True)
    for var, (cal, sid) in INA_PRONOS.items():
        try:
            d = get(f"{INA}/sim/calibrados/{cal}/corridas/last?series_id={sid}&includeProno=true&format=json")
            d["series"][0]["pronosticos"][0]["timestart"]
        except Exception as e:
            print(f"pronóstico INA {var} no disponible:", e)
            _pronostico_ina_guardado(var)
            continue
        (DATA / f"ina_pronostico_{var}.json").write_text(json.dumps(d))
        emit = d.get("forecast_date", "")[:13].replace(":", "")
        filas = [{"t": x["timestart"], "q": x.get("qualifier"), "v": round(x["valor"], 3)}
                 for x in d["series"][0]["pronosticos"]]
        (ARCHIVO_INA / f"{var}_{emit}.json").write_text(
            json.dumps({"var": var, "emitido": d.get("forecast_date"), "pronosticos": filas}))
        print(f"pronóstico INA {var} emitido {d.get('forecast_date')}, {len(filas)} valores")
    # compatibilidad con la versión anterior
    if (DATA / "ina_pronostico_F.json").exists():
        (DATA / "ina_pronostico_formosa.json").write_text((DATA / "ina_pronostico_F.json").read_text())


# Antigüedad máxima (días) de un pronóstico archivado para usarlo si el INA no responde. El de Corrientes
# sale una vez por semana.
MAX_DIAS_GUARDADO = {"F": 3, "P": 3, "C": 7}


def _pronostico_ina_guardado(var):
    """Pone en data/ el último pronóstico archivado del INA; si es viejo, ninguno (sigue el modelo propio)."""
    nombre = {"F": "Formosa", "P": "Pilcomayo", "C": "Corrientes"}[var]
    archivos = sorted(ARCHIVO_INA.glob(f"{var}_*.json"))
    d = json.loads(archivos[-1].read_text()) if archivos else None
    if d is None or (date.today() - date.fromisoformat(d["emitido"][:10])).days > MAX_DIAS_GUARDADO[var]:
        (DATA / f"ina_pronostico_{var}.json").unlink(missing_ok=True)
        if var == "F":
            (DATA / "ina_pronostico_formosa.json").unlink(missing_ok=True)
        AVISOS.append(f"No se pudo leer el pronóstico del INA para {nombre} y no hay uno reciente guardado: se sigue sin él.")
        return
    (DATA / f"ina_pronostico_{var}.json").write_text(json.dumps({
        "forecast_date": d["emitido"],
        "series": [{"pronosticos": [{"timestart": x["t"], "qualifier": x["q"], "valor": x["v"]}
                                    for x in d["pronosticos"]]}]}))
    AVISOS.append(f"No se pudo leer el pronóstico del INA para {nombre}: se usó el guardado del {d['emitido'][:10]}.")


# Respaldo: lectura más reciente de Prefectura vía rioalert.com.ar, que la publica a primera hora;
# el INA la carga recién a media mañana. La serie del INA y las lecturas de Prefectura no están en
# la misma escala (en Formosa el valor diario del INA da 7-9 cm más que la lectura de las 12 h; en
# Pilcomayo, 4-8 cm menos): modelo._altura las pasa a la escala del INA antes de usarlas.
RIOALERT_IDS = {57: "formosa_paraguay", 55: "pilcomayo_paraguay", 19: "corrientes"}
ARCHIVO_LECTURAS = Path(__file__).parent / "salida" / "lecturas_prefectura.csv"
# Lecturas que Prefectura corrigió en su web y rioalert puede seguir dando con el valor viejo. Se cargan a mano,
# después de ver la corrección en Prefectura: (serie, hora de la lectura, valor viejo, valor corregido).
LECTURAS_CORREGIDAS = [("57", "2026-12-30T21:00:00-03:00", 10.90, 10.79)]

# Lecturas con un salto llamativo que se comprobaron en la web de Prefectura: (serie, hora de la lectura, valor).
LECTURAS_CONFIRMADAS = []


class LecturaLlamativa(SystemExit):
    """Corta la corrida: pedido de Santiago (31/12/2026), es preferible no actualizar la página antes que
    publicar un dato erróneo. Queda en línea la última versión publicada."""

    def __init__(self, detalle):
        super().__init__(
            f"NO PUBLICAR: {detalle} No se actualiza el pronóstico ni la página: queda lo que ya está publicado. No "
            "hagas commit ni push de nada de esta corrida, ni cambies el código para saltear este control. Avisá en el "
            "resumen qué lectura es y que hay que comprobarla en https://contenidosweb.prefecturanaval.gob.ar/alturas/. "
            "Si Prefectura la confirma, se agrega a datos.LECTURAS_CONFIRMADAS; si la corrigió, a LECTURAS_CORREGIDAS.")


def controlar_salto(sid, u, filas):
    """Frena si la lectura cambió demasiado desde la anterior archivada (de hasta 24 h antes): más de 8 cm más 1 cm
    por hora, o sea 11 cm en 3 h y 20 en 12 h. Sin falsas alarmas en Formosa (1296 pares de lecturas del INA y
    todas las de esta crecida) ni en Pilcomayo arriba de 7 m; en Corrientes arriba de 7 m, 1 en 224. El 30/12/2026
    Prefectura informó 10,90 por 10,79: 19 cm en 3 h."""
    if any(s == str(sid) and t == u["medidoEn"] and abs(v - u["valor"]) < 0.005 for s, t, v in LECTURAS_CONFIRMADAS):
        return
    t = datetime.fromisoformat(u["medidoEn"])
    previas = [(datetime.fromisoformat(x[2]), float(x[3])) for x in filas[1:] if x[0] == str(sid)]
    previas = [p for p in previas if timedelta(0) < t - p[0] <= timedelta(hours=24)]
    if not previas:
        return
    t0, v0 = max(previas)
    horas = (t - t0).total_seconds() / 3600
    if abs(u["valor"] - v0) > 0.08 + 0.01 * horas + 1e-6:
        raise LecturaLlamativa(f"la lectura de {ESTACIONES[int(sid)]} de {u['medidoEn'][:16].replace('T', ' ')} da "
                               f"{u['valor']:.2f} m, contra {v0:.2f} m de {horas:.0f} h antes: un salto llamativo.")


def corregir_lectura(sid, u):
    """La lectura `u` de rioalert con LECTURAS_CORREGIDAS aplicadas: en el valor, si es la corregida, y en las
    variaciones a 24, 48 y 72 h, si salieron de compararla con el valor viejo."""
    u = {**u, "variacion": dict(u["variacion"])}
    for serie, cuando, viejo, nuevo in LECTURAS_CORREGIDAS:
        if serie != str(sid):
            continue
        t, mala = datetime.fromisoformat(u["medidoEn"]), datetime.fromisoformat(cuando)
        if t == mala and abs(u["valor"] - viejo) < 0.005:
            print(f"lectura de {cuando[:16]} corregida a mano: {viejo} -> {nuevo}")
            u["valor"] = nuevo
            u["variacion"] = {k: None if v is None else round(v + nuevo - viejo, 2) for k, v in u["variacion"].items()}
            continue
        for k, h in (("h24", 24), ("h48", 48), ("h72", 72)):
            v = u["variacion"].get(k)
            cerca = abs(t - timedelta(hours=h) - mala) <= timedelta(hours=3)
            if v is not None and cerca and abs(u["valor"] - v - viejo) < 0.005:
                u["variacion"][k] = round(v + viejo - nuevo, 2)
    return u


def alturas_respaldo():
    try:
        d = get("https://rioalert.com.ar/api/v1/localidades")["datos"]
    except Exception as e:
        print("rioalert no respondió:", e)
        return
    estados = {x["localidad"]["id"]: x.get("estado") or {} for x in d}
    out = {}
    for sid, rid in RIOALERT_IDS.items():
        e = estados.get(rid, {})
        u = e.get("ultima")
        if u and u.get("valor") is not None and u.get("fuenteId") == "pna":
            # variación respecto de 24, 48 y 72 h antes: da la lectura de la misma hora de los
            # días anteriores, para medir la diferencia de escala con el INA
            out[str(sid)] = corregir_lectura(sid, {"medidoEn": u["medidoEn"], "valor": u["valor"],
                                                   "variacion": e.get("variacionM") or {}})
    # archivo de lecturas, una fila por lectura: sirve para estimar la diferencia de escala y para mostrar
    # la altura de hoy. Si Prefectura corrige una lectura ya archivada, se guarda la corregida.
    import csv
    ARCHIVO_LECTURAS.parent.mkdir(parents=True, exist_ok=True)
    filas = [["serie", "estacion", "medido_en", "valor", "var_24h", "var_48h", "var_72h"]]
    if ARCHIVO_LECTURAS.exists():
        with open(ARCHIVO_LECTURAS, newline="") as f:
            filas = list(csv.reader(f))
    for k, v in out.items():
        controlar_salto(k, v, filas)
    (DATA / "respaldo_pna.json").write_text(json.dumps(out))
    donde = {(x[0], x[2]): i for i, x in enumerate(filas)}
    for k, v in out.items():
        va = v["variacion"]
        x = [k, ESTACIONES[int(k)], v["medidoEn"], v["valor"], va.get("h24"), va.get("h48"), va.get("h72")]
        i = donde.get((k, v["medidoEn"]))
        if i is None:
            filas.append(x)
        elif float(filas[i][3]) != float(v["valor"]):
            print(f"Prefectura corrigió la lectura de {x[1]} de {x[2][:16]}: {filas[i][3]} -> {x[3]}")
            filas[i] = x
    with open(ARCHIVO_LECTURAS, "w", newline="") as f:
        csv.writer(f).writerows(filas)
    print("respaldo Prefectura (rioalert):", {ESTACIONES[int(k)]: (v["medidoEn"][:16], v["valor"]) for k, v in out.items()})


def lluvia_historica():
    fin = (date.today() - timedelta(days=1)).strftime("%Y%m%d")
    for nombre, (lat, lon) in PUNTOS_LLUVIA.items():
        d = get("https://power.larc.nasa.gov/api/temporal/daily/point?parameters=PRECTOTCORR"
                f"&community=AG&latitude={lat}&longitude={lon}&start=20060101&end={fin}&format=JSON")
        (DATA / f"rain_{nombre}.json").write_text(json.dumps(d))
        print("lluvia", nombre, "ok")


def lluvia_pronostico():
    hoy = date.today()
    out = {}
    for nombre, sid in GFS_AREAL.items():
        try:
            d = get(f"{INA}/obs/areal/observaciones?series_id={sid}"
                    f"&timestart={(hoy - timedelta(days=3)).isoformat()}"
                    f"&timeend={(hoy + timedelta(days=15)).isoformat()}&format=json")
            out[nombre] = [(x["timestart"][:10], x["valor"], (x.get("timeupdate") or "")[:16]) for x in d]
        except Exception as e:
            out[nombre] = []
            print("sin GFS para", nombre, e)
    (DATA / "gfs_areal.json").write_text(json.dumps(out))
    print("GFS por cuenca:", {k: round(sum(x[1] for x in s if x[0] >= hoy.isoformat()), 1) for k, s in out.items()})


def lluvia_ina_reciente(dias=150):
    hoy = date.today()
    out = {}
    for nombre, fuentes in INA_LLUVIA_OBS.items():
        out[nombre] = {}
        for f, sid in fuentes.items():
            try:
                d = get(f"{INA}/obs/areal/observaciones?series_id={sid}"
                        f"&timestart={(hoy - timedelta(days=dias)).isoformat()}"
                        f"&timeend={(hoy + timedelta(days=1)).isoformat()}&format=json")
                out[nombre][f] = sorted((x["timestart"][:10], x["valor"]) for x in d)
            except Exception as e:
                out[nombre][f] = []
                print("sin lluvia INA", f, nombre, e)
    (DATA / "lluvia_ina.json").write_text(json.dumps(out))
    print("lluvia INA, último día por fuente:",
          {f: max((v[f][-1][0] for v in out.values() if v[f]), default=None) for f in ("campo", "cpc")})


ARCHIVO_LLUVIA = Path(__file__).parent / "salida" / "lluvia_pronostico_archivo"
OPEN_METEO_MODELOS = ["gfs_seamless", "ecmwf_ifs025"]


def archivar_lluvia_pronostico():
    """Guarda el pronóstico de lluvia de cada corrida, para medir más adelante cuánto le erra
    en cada cuenca y calibrar cuánto peso darle en el modelo:
    - el GFS por cuenca del INA (el que usa hoy el modelo; data/gfs_areal.json), y
    - GFS y ECMWF actualizados de Open-Meteo en los 7 puntos de lluvia, a 16 días (más los 3
      días previos). Esta copia también queda en data/openmeteo_lluvia.json: el modelo usa el
      promedio de los dos como lluvia futura y para completar los días todavía sin medir."""
    from datetime import datetime, timezone
    ahora = datetime.now(timezone.utc) - timedelta(hours=3)
    sello = ahora.strftime("%Y-%m-%d_%Hh")
    ARCHIVO_LLUVIA.mkdir(parents=True, exist_ok=True)
    gfs = DATA / "gfs_areal.json"
    if gfs.exists():
        (ARCHIVO_LLUVIA / f"{sello}_ina_gfs.json").write_text(gfs.read_text())
    nombres = list(PUNTOS_LLUVIA)
    lat = ",".join(str(PUNTOS_LLUVIA[n][0]) for n in nombres)
    lon = ",".join(str(PUNTOS_LLUVIA[n][1]) for n in nombres)
    try:
        d = get("https://api.open-meteo.com/v1/forecast?latitude=" + lat + "&longitude=" + lon
                + "&daily=precipitation_sum&forecast_days=16&past_days=3"
                + "&timezone=America%2FArgentina%2FBuenos_Aires"
                + "&models=" + ",".join(OPEN_METEO_MODELOS), tries=2)
        d = d if isinstance(d, list) else [d]
        out = {"emitido": ahora.strftime("%Y-%m-%dT%H:%M-03:00"), "puntos": {}}
        for n, x in zip(nombres, d):
            dd = x["daily"]
            out["puntos"][n] = {"fecha": dd["time"],
                                **{m: dd.get(f"precipitation_sum_{m}") for m in OPEN_METEO_MODELOS}}
        (ARCHIVO_LLUVIA / f"{sello}_openmeteo.json").write_text(json.dumps(out))
        (DATA / "openmeteo_lluvia.json").write_text(json.dumps(out))  # lo usa el modelo
        hoy = ahora.strftime("%Y-%m-%d")
        tot = {m: round(sum(sum(v for f, v in zip(out["puntos"][n]["fecha"], out["puntos"][n][m])
                                if v and hoy < f <= (ahora + timedelta(days=7)).strftime("%Y-%m-%d"))
                            for n in ("asuncion", "jejui")) / 2, 1)
               for m in OPEN_METEO_MODELOS}
        print("pronóstico de lluvia archivado:", sello, "| 7 días Asunción-Jejuí (mm):", tot)
    except Exception as e:
        # Open-Meteo limita por IP y la IP de la nube es compartida: a veces responde 429.
        # Respaldo 1: los mismos modelos (GFS y ECMWF) leídos directo de sus datos abiertos en AWS.
        # Respaldo 2: el último pronóstico archivado (Open-Meteo o directo), si tiene menos de 30 h
        # (el modelo descarta los más viejos y entonces usa el GFS del INA).
        print("Open-Meteo no respondió:", e)
        try:
            out = lluvia_directa()
            ok = [m for m in ("gfs", "ecmwf")
                  if sum(v is not None for v in out["puntos"]["asuncion"][m]) >= 7]
            if not ok:
                raise RuntimeError("ni GFS ni ECMWF directo tienen al menos 7 días")
            out["emitido"] = ahora.strftime("%Y-%m-%dT%H:%M-03:00")
            out["fuente"] = " + ".join(m.upper() for m in ok) + ", datos abiertos de " \
                + " y ".join({"gfs": "NOAA", "ecmwf": "ECMWF"}[m] for m in ok)
            for p in out["puntos"].values():
                for m in ("gfs", "ecmwf"):
                    if m not in ok:
                        p.pop(m)
            (ARCHIVO_LLUVIA / f"{sello}_gfs_ecmwf.json").write_text(json.dumps(out))
            (DATA / "openmeteo_lluvia.json").write_text(json.dumps(out))  # lo usa el modelo
            print("se usa", out["fuente"], "en lugar de Open-Meteo")
            return
        except Exception as e2:
            print("GFS/ECMWF directo tampoco:", e2)
        previos = sorted(list(ARCHIVO_LLUVIA.glob("*_openmeteo.json")) + list(ARCHIVO_LLUVIA.glob("*_gfs_ecmwf.json")))
        if previos:
            (DATA / "openmeteo_lluvia.json").write_text(previos[-1].read_text())
            print("se usa el último pronóstico archivado:", previos[-1].name)
        else:
            print("sin pronóstico archivado: se usa el GFS del INA")


# ---------------------------------------- GFS y ECMWF directo (respaldo de Open-Meteo)
# Open-Meteo limita por IP y la IP de la nube es compartida: a veces responde 429. Los mismos
# dos modelos se publican abiertos en Google Cloud y en AWS (dos copias: si una falla se usa la
# otra; el balde de ECMWF en AWS frena con 503 "SlowDown" si se le piden muchos archivos
# seguidos), en GRIB2 con un índice por archivo: se baja solo el
# mensaje de lluvia acumulada desde el inicio de la corrida (~120 kB GFS 0,5°, ~310 kB ECMWF
# 0,25°), no el archivo entero. Necesita el paquete eccodes (pip install eccodes).
GFS_ESPEJOS = ("https://storage.googleapis.com/global-forecast-system",
               "https://noaa-gfs-bdp-pds.s3.amazonaws.com")
ECMWF_ESPEJOS = ("https://storage.googleapis.com/ecmwf-open-data",
                 "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com")
DIRECTO_VENTANA = 0.25  # grados a cada lado del punto: promedio en un cuadrado de ~0,5° (como NASA POWER)


def _get_bytes(url, rango=None, tries=5):
    for i in range(tries):
        try:
            h = {"User-Agent": "pronostico-rio/1.0"}
            if rango:
                h["Range"] = "bytes=%d-%d" % rango
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404) or i == tries - 1:  # en S3, 403/404 = no existe
                raise
            time.sleep(3 * (i + 1))
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(3 * (i + 1))


def _get_espejos(rutas, rango=None):
    """rutas: la misma ruta en cada espejo; devuelve la primera que responde."""
    for i, url in enumerate(rutas):
        try:
            return _get_bytes(url, rango, tries=3)
        except Exception:
            if i == len(rutas) - 1:
                raise


def _existe(rutas):
    try:
        _get_espejos(rutas, (0, 0))
        return True
    except Exception:
        return False


def _grib_puntos(msg, factor=1.0):
    """Promedio del campo del mensaje GRIB2 en un cuadrado alrededor de cada punto de lluvia."""
    import eccodes
    import numpy as np
    h = eccodes.codes_new_from_message(msg)
    try:
        g = {k: eccodes.codes_get(h, k) for k in (
            "Ni", "Nj", "latitudeOfFirstGridPointInDegrees", "longitudeOfFirstGridPointInDegrees",
            "iDirectionIncrementInDegrees", "jDirectionIncrementInDegrees", "jScansPositively")}
        v = eccodes.codes_get_values(h).reshape(g["Nj"], g["Ni"])
    finally:
        eccodes.codes_release(h)
    dj = g["jDirectionIncrementInDegrees"] * (1 if g["jScansPositively"] else -1)
    lats = g["latitudeOfFirstGridPointInDegrees"] + dj * np.arange(g["Nj"])
    lons = g["longitudeOfFirstGridPointInDegrees"] + g["iDirectionIncrementInDegrees"] * np.arange(g["Ni"])
    out = {}
    for n, (la, lo) in PUNTOS_LLUVIA.items():
        dlon = (lons - lo + 180) % 360 - 180
        fi = np.abs(lats - la) <= DIRECTO_VENTANA + 1e-6
        fj = np.abs(dlon) <= DIRECTO_VENTANA + 1e-6
        out[n] = max(0.0, float(np.nanmean(v[np.ix_(fi, fj)])) * factor)
    return out


class _Modelo:
    """Corridas y pasos disponibles de un modelo en AWS y cómo leer su lluvia acumulada."""
    def __init__(self, nombre, horas_corrida, paso_max, pasos):
        self.nombre, self.horas_corrida, self.paso_max, self.pasos = nombre, horas_corrida, paso_max, pasos

    def paso_cercano(self, s):
        return min(self.pasos, key=lambda p: (abs(p - s), p))


def _gfs_url(ini, s, ext=""):
    return [f"{b}/gfs.{ini:%Y%m%d}/{ini:%H}/atmos/gfs.t{ini:%H}z.pgrb2.0p50.f{s:03d}{ext}" for b in GFS_ESPEJOS]


def _gfs_leer(ini, s):
    import re
    idx = _get_espejos(_gfs_url(ini, s, ".idx")).decode().splitlines()
    for i, linea in enumerate(idx):
        # lluvia acumulada desde el inicio: "APCP:surface:0-N hour acc" o "0-N day acc"
        if re.search(r":APCP:surface:0-\d+ (hour|day) acc", linea):
            a = int(linea.split(":")[1])
            z = int(idx[i + 1].split(":")[1]) - 1
            return _grib_puntos(_get_espejos(_gfs_url(ini, s), (a, z)))
    raise ValueError("sin APCP en GFS %s f%03d" % (ini, s))


def _ecmwf_url(ini, s, ext):
    return [f"{b}/{ini:%Y%m%d}/{ini:%H}z/ifs/0p25/oper/{ini:%Y%m%d%H}0000-{s}h-oper-fc{ext}" for b in ECMWF_ESPEJOS]


def _ecmwf_leer(ini, s):
    for linea in _get_espejos(_ecmwf_url(ini, s, ".index")).decode().splitlines():
        x = json.loads(linea)
        if x.get("param") == "tp":
            a = x["_offset"]
            msg = _get_espejos(_ecmwf_url(ini, s, ".grib2"), (a, a + x["_length"] - 1))
            return _grib_puntos(msg, factor=1000.0)  # m -> mm
    raise ValueError("sin tp en ECMWF %s %dh" % (ini, s))


GFS_DIRECTO = _Modelo("gfs", (0, 6, 12, 18), 384, list(range(0, 385, 3)))
ECMWF_DIRECTO = _Modelo("ecmwf", (0, 12), 360, list(range(0, 145, 3)) + list(range(150, 361, 6)))


def _ultima_corrida(m, ahora_utc, existe):
    """Última corrida completa (ya está su último paso) en las últimas 36 h."""
    from datetime import datetime
    t = datetime(ahora_utc.year, ahora_utc.month, ahora_utc.day)
    for h in range(int((ahora_utc - t).total_seconds() // 3600), -37, -1):
        ini = t + timedelta(hours=h)
        if ini.hour in m.horas_corrida and ini <= ahora_utc and existe(ini, m.paso_max):
            return ini
    return None


def lluvia_directa(dias_previos=3, dias=16):
    """Lluvia diaria pronosticada por GFS (NOAA) y ECMWF (IFS) en los 7 puntos, por día
    argentino (03 a 03 UTC), leída directo de sus datos abiertos (Google Cloud o AWS). Mismo formato que la
    copia de Open-Meteo (data/openmeteo_lluvia.json), para usarla en su lugar si no responde.
    Cada día sale de la corrida más nueva que ya había empezado al comenzar el día: la última
    completa para los días que vienen; la de 00 UTC de cada día para hoy y los días previos."""
    from concurrent.futures import ThreadPoolExecutor
    from datetime import datetime, timezone
    ahora = datetime.now(timezone.utc).replace(tzinfo=None)
    hoy = (ahora - timedelta(hours=3)).date()
    fechas = [hoy + timedelta(days=k) for k in range(-dias_previos, dias)]
    leer = {"gfs": _gfs_leer, "ecmwf": _ecmwf_leer}
    urls = {"gfs": lambda ini, s: _gfs_url(ini, s, ".idx"), "ecmwf": lambda ini, s: _ecmwf_url(ini, s, ".index")}
    out = {"puntos": {n: {"fecha": [f.isoformat() for f in fechas]} for n in PUNTOS_LLUVIA},
           "corridas": {}}
    for m in (GFS_DIRECTO, ECMWF_DIRECTO):
        R = _ultima_corrida(m, ahora, lambda ini, s: _existe(urls[m.nombre](ini, s)))
        corridas = sorted({R} if R else set()) + [datetime(f.year, f.month, f.day) for f in fechas if f <= hoy]
        plan = {}  # fecha -> (corrida, paso inicio, paso fin)
        for f in fechas:
            a = datetime(f.year, f.month, f.day, 3)
            for ini in sorted(set(corridas), reverse=True):
                s0 = int((a - ini).total_seconds() // 3600)
                if s0 < 0 or ini > ahora or s0 + 24 > m.paso_max + 3:
                    continue
                p0, p1 = m.paso_cercano(s0), m.paso_cercano(s0 + 24)
                if p1 > p0:
                    plan[f] = (ini, p0, p1)
                    break
        pedidos = {(ini, p) for ini, p0, p1 in plan.values() for p in (p0, p1) if p > 0}

        def uno(k):
            try:
                return k, leer[m.nombre](*k)
            except Exception as e:
                return k, None
        with ThreadPoolExecutor(4) as ex:
            acum = dict(ex.map(uno, sorted(pedidos)))
        for n in PUNTOS_LLUVIA:
            serie = []
            for f in fechas:
                v = None
                if f in plan:
                    ini, p0, p1 = plan[f]
                    a0 = {k: 0.0 for k in PUNTOS_LLUVIA} if p0 == 0 else acum.get((ini, p0))
                    a1 = acum.get((ini, p1))
                    if a0 is not None and a1 is not None:
                        v = round(max(0.0, a1[n] - a0[n]), 1)
                serie.append(v)
            out["puntos"][n][m.nombre] = serie
        ok = sum(v is not None for v in out["puntos"]["asuncion"][m.nombre])
        out["corridas"][m.nombre] = R.strftime("%Y-%m-%dT%HZ") if R else None
        print(f"{m.nombre.upper()} directo: corrida {out['corridas'][m.nombre]}, {ok} de {len(fechas)} días")
    return out


# ---------------------------------------------------------- SMN: modelo WRF 4 km
# El Servicio Meteorológico Nacional publica abierto su modelo WRF determinístico (4 km,
# 72 h, corridas 00/06/12/18 UTC) en AWS. Cada salida horaria es un netCDF de ~35 MB con
# muchas variables; PP es la lluvia de esa hora (mm). Se lee solo el bloque de PP de cada
# archivo con pedidos por rango (~1,6 MB), no el archivo entero.
SMN_WRF = "https://smn-ar-wrf.s3.amazonaws.com"
SMN_VENTANA = 3  # celdas a cada lado del punto: promedio en un cuadrado de ~28 km


class _ArchivoRemoto:
    """Archivo de solo lectura sobre HTTP con pedidos por rango, para abrirlo con h5py."""
    BLOQUE = 1 << 18

    def __init__(self, url):
        import io
        self.url, self.pos, self.cache = url, 0, {}
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "pronostico-rio/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def _rango(self, a, z):
        for i in range(3):
            try:
                req = urllib.request.Request(self.url, headers={"User-Agent": "pronostico-rio/1.0",
                                                                "Range": f"bytes={a}-{z}"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    return r.read()
            except Exception:
                if i == 2:
                    raise
                time.sleep(3 * (i + 1))

    def _bloque(self, b):
        if b not in self.cache:
            a = b * self.BLOQUE
            self.cache[b] = self._rango(a, min(a + self.BLOQUE, self.size) - 1)
        return self.cache[b]

    def readable(self): return True
    def seekable(self): return True
    def writable(self): return False
    def tell(self): return self.pos
    def close(self): pass
    @property
    def closed(self): return False
    def flush(self): pass

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if n > self.BLOQUE:  # lectura grande (el bloque de datos de una variable): directa
            out = self._rango(self.pos, self.pos + n - 1)
        else:
            out = bytearray()
            while len(out) < n:
                p = self.pos + len(out)
                b = p // self.BLOQUE
                blk = self._bloque(b)
                out += blk[p - b * self.BLOQUE: p - b * self.BLOQUE + n - len(out)]
            out = bytes(out)
        self.pos += n
        return out

    def readinto(self, buf):
        d = self.read(len(buf))
        buf[:len(d)] = d
        return len(d)


def _smn_corridas(dia):
    """Corridas del día (date UTC) con las 73 salidas horarias ya publicadas: {hora: n}."""
    import re
    url = f"{SMN_WRF}/?list-type=2&prefix=DATA/WRF/DET/{dia:%Y/%m/%d}/"
    req = urllib.request.Request(url, headers={"User-Agent": "pronostico-rio/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        xml = r.read().decode()
    n = {}
    for h in re.findall(r"<Key>DATA/WRF/DET/\d{4}/\d\d/\d\d/(\d\d)/WRFDETAR_01H_", xml):
        n[int(h)] = n.get(int(h), 0) + 1
    return {h: c for h, c in n.items() if c >= 73}


def _smn_url(ini, f):
    return (f"{SMN_WRF}/DATA/WRF/DET/{ini:%Y/%m/%d/%H}/"
            f"WRFDETAR_01H_{ini:%Y%m%d_%H}_{f:03d}.nc")


def _smn_leer(url, variables):
    import h5py
    with h5py.File(_ArchivoRemoto(url), "r") as f:
        return [f[v][0] if f[v].ndim == 3 else f[v][:] for v in variables]


def _smn_leer_hora(args):
    import numpy as np
    r, f_, ventanas = args
    pp, = _smn_leer(_smn_url(r, f_), ("PP",))
    return {n: float(np.nanmean(pp[w])) for n, w in ventanas.items()}


def lluvia_smn_wrf():
    """Lluvia diaria pronosticada por el WRF del SMN en los 7 puntos de lluvia, por día
    argentino (00 a 24 h), desde hoy hasta el último día completo de la última corrida
    (2 a 3 días más). Las horas de hoy anteriores al inicio de la última corrida salen de
    las corridas previas. Guarda data/smn_wrf_lluvia.json y una copia en el archivo de
    pronósticos de lluvia."""
    import h5py
    import numpy as np
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    from datetime import datetime, timezone
    ahora = datetime.now(timezone.utc).replace(tzinfo=None)
    corridas = []
    for d in (ahora.date() - timedelta(days=1), ahora.date()):
        corridas += [datetime(d.year, d.month, d.day, h) for h in _smn_corridas(d)]
    corridas.sort()
    if not corridas:
        raise RuntimeError("el SMN no tiene corridas completas del WRF de ayer ni de hoy")
    ult = corridas[-1]
    hoy = (ahora - timedelta(hours=3)).date()
    inicio = datetime(hoy.year, hoy.month, hoy.day, 4)   # hora que termina 01:00 ART de hoy
    fin_cob = ult + timedelta(hours=72)
    # último día argentino completo: su última hora termina a las 03 UTC del día siguiente
    ultimo_dia = (fin_cob - timedelta(hours=4)).date()
    if datetime(ultimo_dia.year, ultimo_dia.month, ultimo_dia.day, 3) + timedelta(days=1) > fin_cob:
        ultimo_dia -= timedelta(days=1)
    horas = []
    t = inicio
    while t <= datetime(ultimo_dia.year, ultimo_dia.month, ultimo_dia.day, 3) + timedelta(days=1):
        r = max((c for c in corridas if c < t <= c + timedelta(hours=72)), default=None)
        if r is None:
            raise RuntimeError(f"ninguna corrida del WRF cubre la hora {t:%Y-%m-%d %H} UTC")
        horas.append((t, r, int((t - r).total_seconds() // 3600)))
        t += timedelta(hours=1)

    # h5py no lee en paralelo con hilos: se usan procesos (el principal no abre archivos)
    ex = ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("fork"))
    lat, lon = ex.submit(_smn_leer, _smn_url(ult, 1), ("lat", "lon")).result()  # grilla fija
    ventanas = {}
    for n, (la, lo) in PUNTOS_LLUVIA.items():
        i, j = np.unravel_index(((lat - la) ** 2 + (lon - lo) ** 2).argmin(), lat.shape)
        ventanas[n] = (slice(i - SMN_VENTANA, i + SMN_VENTANA + 1),
                       slice(j - SMN_VENTANA, j + SMN_VENTANA + 1))

    with ex:
        valores = list(ex.map(_smn_leer_hora, [(r, f_, ventanas) for _, r, f_ in horas]))
    diario = {}
    for (t, r, f_), v in zip(horas, valores):
        dia = (t - timedelta(hours=4)).date().isoformat()
        for n, x in v.items():
            diario.setdefault(n, {}).setdefault(dia, 0.0)
            diario[n][dia] += x
    fechas = sorted(next(iter(diario.values())))
    out = {"emitido": (ult - timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M-03:00"),
           "corrida": f"{ult:%Y-%m-%d %H} UTC",
           "corridas_usadas": sorted({f"{r:%Y-%m-%d %H} UTC" for _, r, _ in horas}),
           "puntos": {n: {"fecha": fechas, "smn_wrf": [round(diario[n][d], 1) for d in fechas]}
                      for n in PUNTOS_LLUVIA}}
    (DATA / "smn_wrf_lluvia.json").write_text(json.dumps(out))
    ARCHIVO_LLUVIA.mkdir(parents=True, exist_ok=True)
    sello = (ahora - timedelta(hours=3)).strftime("%Y-%m-%d_%Hh")
    (ARCHIVO_LLUVIA / f"{sello}_smn_wrf.json").write_text(json.dumps(out))
    aj = {d: round((diario["asuncion"][d] + diario["jejui"][d]) / 2, 1) for d in fechas}
    print("WRF del SMN, corrida", out["corrida"], "| Asunción-Jejuí por día (mm):", aj)
    return out


# Pronóstico experimental de Asunción (modelo GR4J, B. A. Pereira Zelaya y A. Wehrle Martínez): 60 días con percentiles.
# No tiene API: los datos van dentro del gráfico Plotly de cada informe. Se archiva cada emisión en
# salida/asuncion_archivo/AAAA-MM-DD.json para medir su acierto antes de usarlo en el modelo
# (ver /metodo/: Pilcomayo(t) ≈ Asunción(t−1) + 0,69 m). Todavía NO entra en el pronóstico.
ASUNCION = "https://bpereirapy.github.io/riopy-asuncion/"
ARCHIVO_ASUNCION = Path(__file__).parent / "salida" / "asuncion_archivo"


def _get_texto(url, tries=3):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "pronostico-rio/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read().decode("utf-8")
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(5 * (i + 1))


def _plotly_trazas(html):
    import re
    dec = json.JSONDecoder()
    trazas = []
    for m in re.finditer(r"Plotly\.newPlot\(\s*[\"'][^\"']+[\"']\s*,\s*", html):
        data, _ = dec.raw_decode(html, m.end())
        trazas += data
    return trazas


def _asuncion_extraer(html):
    """Series del informe: pronóstico de altura (p5..p95), caudales y lo observado."""
    import re
    tr = _plotly_trazas(html)
    dia = lambda xs: [x[:10] for x in xs]
    out = {"pronostico": {}, "observado": {}}
    for i, t in enumerate(tr):
        n = t.get("name") or ""
        if n.startswith("Pronóstico P") and "–" in n:
            lo, hi = re.findall(r"P(\d+)", n)
            out["pronostico"]["fecha"] = dia(t["x"])
            out["pronostico"]["p" + lo] = t["y"]
            out["pronostico"]["p" + hi] = tr[i - 1]["y"]  # la traza anterior es el borde superior
        elif n == "Pronóstico (mediana)":
            out["pronostico"]["fecha"] = dia(t["x"])
            out["pronostico"]["p50"] = t["y"]
        elif n == "Q Asunción (mediana)":
            out["pronostico"]["q50"] = t["y"]
        elif n == "aporte Murtinho (pronóstico)":
            out["pronostico"]["q_murtinho"] = t["y"]
        elif n == "aporte afluentes":
            out["pronostico"]["q_afluentes"] = t["y"]
        elif n.startswith("Observado"):
            out["observado"]["fecha"] = dia(t["x"])
            out["observado"]["h"] = t["y"]
        elif n == "Q Asunción observado":
            out["observado"]["fecha_q"] = dia(t["x"])
            out["observado"]["q"] = t["y"]
        elif n.startswith("Murtinho medido"):
            out["observado"]["fecha_murtinho_12d"] = dia(t["x"])
            out["observado"]["q_murtinho_12d"] = t["y"]
    if "p50" not in out["pronostico"]:
        raise ValueError("no se encontró la mediana del pronóstico")
    return out


def asuncion():
    """Archiva las emisiones del pronóstico de Asunción que todavía no están guardadas
    (la portada, que es la última, y las del archivo de la página)."""
    import re
    ARCHIVO_ASUNCION.mkdir(parents=True, exist_ok=True)
    portada = _get_texto(ASUNCION)
    urls = {}
    for f in re.findall(r"informes/PREVISION_RIOPY_ASUNCION_(\d{8})\.html",
                        _get_texto(ASUNCION + "archivo.html")):
        urls[f"{f[:4]}-{f[4:6]}-{f[6:]}"] = ASUNCION + f"informes/PREVISION_RIOPY_ASUNCION_{f}.html"
    nuevas = []
    for em in sorted(urls):
        destino = ARCHIVO_ASUNCION / f"{em}.json"
        if destino.exists():
            continue
        d = _asuncion_extraer(_get_texto(urls[em]))
        destino.write_text(json.dumps({"emision": em, "fuente": urls[em], **d}))
        nuevas.append(em)
    # La portada puede traer una emisión que todavía no está en el archivo: su fecha es el último
    # día observado (el pronóstico arranca al día siguiente).
    d = _asuncion_extraer(portada)
    em = (date.fromisoformat(d["pronostico"]["fecha"][0]) - timedelta(days=1)).isoformat()
    destino = ARCHIVO_ASUNCION / f"{em}.json"
    if not destino.exists():
        destino.write_text(json.dumps({"emision": em, "fuente": ASUNCION, **d}))
        nuevas.append(em)
    p = d["pronostico"]
    pico = max(range(len(p["p50"])), key=lambda i: p["p50"][i])
    print(f"pronóstico de Asunción: emisión {em}, nuevas archivadas {nuevas or 'ninguna'} | "
          f"mediana +1 d {p['p50'][0]:.2f} m, pico {p['p50'][pico]:.2f} m el {p['fecha'][pico]}")


ASUNCION_OBSERVADA = Path(__file__).parent / "salida" / "asuncion_observada.csv"


def asuncion_observada():
    """Agrega a salida/asuncion_observada.csv los últimos 15 días de altura en el puerto de
    Asunción que publica la DMH del Paraguay (página 1 de la tabla; ver asuncion_dmh.py)."""
    import pandas as pd
    import asuncion_dmh as AD
    filas = AD.filas_html(AD._get(AD.URL.format(1), tries=3))
    if not filas:
        raise ValueError("la página de la DMH no trajo lecturas")
    nuevo = pd.DataFrame([(pd.to_datetime(d, format="%d-%m-%Y"), float(v)) for d, v in filas],
                         columns=["fecha", "A"]).set_index("fecha")
    if ASUNCION_OBSERVADA.exists():
        viejo = pd.read_csv(ASUNCION_OBSERVADA, index_col=0, parse_dates=True)
        nuevo = pd.concat([viejo[~viejo.index.isin(nuevo.index)], nuevo])
    nuevo.sort_index().to_csv(ASUNCION_OBSERVADA, float_format="%.2f")
    ult = nuevo.sort_index().iloc[-1]
    print(f"Asunción observada (DMH): {ult.name.date()} {ult.A:.2f} m")


ARRIBA_OBSERVADA = Path(__file__).parent / "salida" / "arriba_observada.csv"


def arriba_observada():
    """Agrega a salida/arriba_observada.csv los últimos 15 días de Concepción (Co), Vallemí (V) y
    Pilar (L, aguas abajo de Formosa) que publica la DMH del Paraguay (página 1 de cada tabla; ver asuncion_dmh.py). Concepción entra
    en el modelo (subida de 3 y 7 días) y Pilar también; Vallemí solo se archiva."""
    import pandas as pd
    import asuncion_dmh as AD
    cols = {}
    for nombre in ("concepcion", "vallemi", "pilar"):
        code, col, _ = AD.ESTACIONES[nombre]
        try:
            filas = AD.filas_html(AD._get(AD.URL_BASE.format(code).format(1), tries=3))
        except Exception as e:
            print(f"{nombre} (DMH) no disponible:", e)
            continue
        cols[col] = pd.Series({pd.to_datetime(d, format="%d-%m-%Y"): float(v) for d, v in filas},
                              dtype=float)
    if not cols:
        raise ValueError("la DMH no trajo lecturas de Concepción, Vallemí ni Pilar")
    nuevo = pd.DataFrame(cols)
    nuevo.index.name = "fecha"
    if ARRIBA_OBSERVADA.exists():
        viejo = pd.read_csv(ARRIBA_OBSERVADA, index_col=0, parse_dates=True)
        nuevo = nuevo.combine_first(viejo)
    nuevo = nuevo.sort_index()
    nuevo.to_csv(ARRIBA_OBSERVADA, float_format="%.2f")
    print("Concepción, Vallemí y Pilar (DMH):", {c: f"{nuevo[c].last_valid_index().date()} {nuevo[c].dropna().iloc[-1]:.2f} m"
                                  for c in nuevo})


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    alturas()
    alturas_respaldo()
    pronostico_ina()
    lluvia_historica()
    lluvia_pronostico()
    lluvia_ina_reciente()
    archivar_lluvia_pronostico()
    asuncion()
    try:
        asuncion_observada()
    except Exception as e:
        print("altura observada de Asunción (DMH) no disponible:", e)
    try:
        arriba_observada()
    except Exception as e:
        print("Concepción, Vallemí y Pilar (DMH) no disponibles:", e)
