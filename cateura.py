"""Aviso por los lixiviados de Cateura (Asunción): solo aparece si el río llega a las piletas.

aviso(A) mira la altura OBSERVADA en el puerto de Asunción (no el pronóstico) y devuelve None
mientras no alcance las piletas. Es un cálculo por alturas: no confirma un derrame. Si un
organismo lo confirma, cargar DERRAME_CONFIRMADO y el aviso sale aunque el río esté más bajo.

previo(A, hoy) es el aviso anticipado, 40 cm antes de LLEGA: va solo a la notificación de Santiago
(campo "cateura_previo" de publico/referencias.json) y nunca se muestra en la página.

Alturas (diciembre de 2026): 7,70 m en Asunción = cota 61,8 y piletas entre las cotas 64 y 65
(Municipalidad de Asunción), o sea 9,90 a 10,90 m; el MADES estima que el agua entra con ~11,5 m.
"""
import pandas as pd

LLEGA = 9.90    # cota 64: el río toca la pileta más baja
PREVIO = 9.50   # 40 cm antes de LLEGA: aviso anticipado, solo en la notificación
SUPERA = 10.90  # cota 65: podría pasar por encima del borde
DERRAME_CONFIRMADO = None  # p. ej. {"fecha": "2026-12-28", "fuente": "MADES", "url": "https://..."}

DISTANCIA_KM = 155               # Asunción - Formosa por el río
VELOCIDAD = (0.6, 1.2)           # m/s, supuesto para el río crecido
VOLUMEN_M3 = 120_000             # 120 millones de litros (2015); el volumen actual no está publicado
CAUDAL = 12_000                  # m3/s en Asunción con ~10 m (curva del pronóstico de PEISA)
CROMO, DQO = 1.33, 2558          # mg/L en la pileta (INTN, 2014)
CROMO_LIMITE = 0.05              # mg/L, agua potable (Código Alimentario Argentino, art. 982)
SALTO_MAX = 1.0                  # m por día: un salto mayor se toma como error de lectura
FUENTES = [
    ("Municipalidad de Asunción (cotas)", "https://www.lanacion.com.py/pais/2026/12/19/fiscalia-inspecciona-cateura-y-no-detecta-filtraciones-pero-advierte-riesgo-por-crecida-del-rio/"),
    ("Volumen (2015)", "https://www.abc.com.py/nacionales/cateura-esta-bajo-control-asegura-empo-1439877.html"),
    ("Análisis del INTN (2014)", "https://www.abc.com.py/edicion-impresa/locales/lixiviado-de-cateura-es-altamente-toxico-segun-el-analisis-del-intn-1266850.html"),
]


def dias_viaje():
    """(mínimo, máximo) en días para que el agua de Cateura llegue a Formosa."""
    return tuple(DISTANCIA_KM * 1000 / v / 86400 for v in reversed(VELOCIDAD))


def dilucion(horas=24, parte_del_rio=1.0):
    """Partes de río por cada parte de lixiviado si se vuelca toda la pileta en `horas`."""
    return CAUDAL * parte_del_rio / (VOLUMEN_M3 / (horas * 3600))


def _limpia(A, hoy):
    """Observado hasta `hoy`, sin los saltos que se toman como error de lectura."""
    a = A.dropna().sort_index()[:hoy]
    return a[~(a.diff().abs() > SALTO_MAX)]


def previo(A, hoy):
    """Última altura observada en Asunción y si ya está a 40 cm o menos de las piletas.

    Siempre devuelve el estado (salvo sin datos: None), para que se note si la lectura quedó vieja.
    """
    hoy = pd.Timestamp(hoy)
    a = _limpia(A, hoy)
    if not len(a):
        return None
    altura = round(float(a.iloc[-1]), 2)
    return {"activo": altura >= PREVIO, "altura": altura, "fecha": a.index[-1].strftime("%Y-%m-%d"),
            "dias_sin_lectura": (hoy - a.index[-1]).days, "umbral": PREVIO, "llega": LLEGA,
            "faltan_cm": max(0, round((LLEGA - altura) * 100))}


def aviso(A, hoy):
    """A: serie diaria observada en Asunción. Devuelve el aviso o None si no ocurrió."""
    hoy = pd.Timestamp(hoy)
    dmin, dmax = dias_viaje()
    a = _limpia(A, hoy)
    # sigue visible hasta que pase por Formosa la última agua que tocó las piletas
    recientes = a[hoy - pd.Timedelta(days=int(dmax) + 1):]
    alto = recientes[recientes >= LLEGA]
    if DERRAME_CONFIRMADO:
        nivel, inicio, altura = "confirmado", pd.Timestamp(DERRAME_CONFIRMADO["fecha"]), None
    elif len(alto):
        nivel, altura = ("supera" if alto.max() >= SUPERA else "llega"), float(alto.max())
        # primer día de la racha en ese nivel (tolera bajas breves)
        umbral = SUPERA if nivel == "supera" else LLEGA
        inicio = alto[alto >= umbral].index[0]
        for d, v in a[:inicio][::-1].items():
            if v < umbral:
                break
            inicio = d
    else:
        return None
    normal, peor = dilucion(24), dilucion(6, 0.1)
    return {"nivel": nivel, "altura": altura, "inicio": inicio.strftime("%Y-%m-%d"),
            "llega_desde": (inicio + pd.Timedelta(days=int(dmin))).strftime("%Y-%m-%d"),
            "llega_hasta": (inicio + pd.Timedelta(days=round(dmax))).strftime("%Y-%m-%d"),
            "dias_viaje": [round(dmin, 1), round(dmax, 1)],
            "dilucion": [round(peor), round(normal)],
            "cromo_mg_l": [CROMO / normal, CROMO / peor], "dqo_mg_l": [DQO / normal, DQO / peor],
            "fuente": DERRAME_CONFIRMADO}
