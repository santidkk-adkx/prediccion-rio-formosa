"""Serie diaria observada del río Paraguay en Asunción (DMH Paraguay).

Fuente: Dirección de Meteorología e Hidrología (DMH-DINAC), "Nivel del Río de Asunción",
https://www.meteorologia.gov.py/nivel-rio/vermas_convencional.php?code=2000086218
(datos de la Armada Paraguaya y la ANNP; escala del puerto de Asunción). La página no tiene
descarga: muestra la serie completa (desde 1904) en una tabla paginada de 15 días por página,
así que se recorren todas las páginas y se guardan en caché para poder retomar.

El mismo código (2000086218) es el id_externo de la estación 157 "Asunción" del INA (red
DMH-DINAC), pero esa red no es pública en la API a5 del INA.

Uso: python asuncion_dmh.py   -> historia/asuncion_dmh.csv (fecha, A)

El mismo script baja las otras escalas de la DMH aguas arriba (ver ESTACIONES):
     python asuncion_dmh.py concepcion   -> historia/concepcion_dmh.csv (fecha, Co)
     python asuncion_dmh.py pilar        -> historia/pilar_dmh.csv (fecha, L)
     python asuncion_dmh.py vallemi      -> historia/vallemi_dmh.csv (fecha, V)

No se corre en cada pronóstico: la serie queda fija en historia/ y cada corrida agrega solo los
últimos 15 días (página 1) con datos.asuncion_observada().
"""
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = Path(__file__).parent
DATA = BASE / "data"
CACHE = DATA / "asuncion_dmh_paginas"
URL_BASE = "https://www.meteorologia.gov.py/nivel-rio/vermas_convencional.php?code={}&page={{}}"
URL = URL_BASE.format("2000086218")
# nombre: (código DMH, columna, archivo en historia/)
ESTACIONES = {
    "asuncion": ("2000086218", "A", "asuncion_dmh.csv"),
    "concepcion": ("2000086134", "Co", "concepcion_dmh.csv"),  # ~4 días aguas arriba de Asunción
    "vallemi": ("2000086088", "V", "vallemi_dmh.csv"),         # ~1 día aguas arriba de Concepción
    "pilar": ("2000086255", "L", "pilar_dmh.csv"),             # aguas abajo de Formosa
}


def usar(nombre):
    """Apunta URL, caché y archivo de salida a otra estación de ESTACIONES."""
    global URL, CACHE, COLUMNA, ARCHIVO
    code, COLUMNA, ARCHIVO = ESTACIONES[nombre]
    URL = URL_BASE.format(code)
    CACHE = DATA / ("asuncion_dmh_paginas" if nombre == "asuncion" else f"{nombre}_dmh_paginas")


COLUMNA, ARCHIVO = "A", "asuncion_dmh.csv"
FILA = re.compile(r"<td class=\"text-center\"><span>(\d\d-\d\d-\d{4})</span></td>"
                  r"<td class=\"text-center\"><span>(-?[\d.]+)m</span></td>")


def _get(url, tries=5):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "pronostico-rio/1.0 (investigacion)"})
            with urllib.request.urlopen(req, timeout=90) as r:
                return r.read().decode("utf-8", "replace")
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(5 * (i + 1))


def filas_html(html):
    """[(dd-mm-aaaa, altura en m)] de la tabla de una página."""
    return FILA.findall(re.sub(r"\s+", "", html.split("theDataTable")[-1].split("</table>")[0])
                        .replace('<tdclass="text-center">', '<td class="text-center">'))


def pagina(n, refrescar=False):
    f = CACHE / f"{n:05d}.txt"
    if f.exists() and not refrescar:
        return f.read_text()
    html = _get(URL.format(n))
    filas = filas_html(html)
    txt = "\n".join(f"{d},{v}" for d, v in filas)
    total = re.search(r"un total de (\d+) registros", html)
    f.write_text(txt + (f"\n#total,{total.group(1)}" if total else ""))
    time.sleep(0.2)
    return f.read_text()


def descargar(hilos=4):
    CACHE.mkdir(parents=True, exist_ok=True)
    total = int(pagina(1, refrescar=True).split("#total,")[1])
    n = (total + 14) // 15
    print(f"{total} registros, {n} páginas")
    hechas = [0]

    def una(i):
        pagina(i)
        hechas[0] += 1
        if hechas[0] % 100 == 0:
            print(hechas[0], "páginas", flush=True)

    with ThreadPoolExecutor(hilos) as ex:
        list(ex.map(una, range(2, n + 1)))
    return armar()


def armar():
    import pandas as pd
    filas = []
    for f in sorted(CACHE.glob("*.txt")):
        for linea in f.read_text().splitlines():
            if linea and not linea.startswith("#"):
                d, v = linea.split(",")
                filas.append((pd.to_datetime(d, format="%d-%m-%Y"), float(v)))
    s = pd.DataFrame(filas, columns=["fecha", COLUMNA]).drop_duplicates("fecha", keep="first")
    s = s.set_index("fecha").sort_index()
    s.to_csv(BASE / "historia" / ARCHIVO, float_format="%.2f")
    print(f"{ARCHIVO}: {len(s)} días, {s.index.min().date()} a {s.index.max().date()}")
    return s


if __name__ == "__main__":
    for a in sys.argv[1:]:
        if a in ESTACIONES:
            usar(a)
    if "--armar" in sys.argv:
        armar()
    else:
        descargar()
