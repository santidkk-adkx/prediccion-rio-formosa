"""Página simple para compartir (celular primero) y tarjeta de vista previa para WhatsApp.

Uso: familia.generar(salida_dict, carpeta) escribe carpeta/index.html y carpeta/tarjeta.png.
La dirección pública se toma de URL_PUBLICA (hace falta para la imagen de vista previa).
"""
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import quote

import matplotlib
import numpy as np

import cateura

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

BASE = Path(__file__).parent
URL_PUBLICA = os.environ.get("URL_PUBLICA", "https://santidkk-adkx.github.io/rio-formosa/")
TAUS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
VENTANAS = (3, 7, 14)
# Mensaje del botón de WhatsApp: sin alturas, para que no queden viejas al reenviarlo
TEXTO_COMPARTIR = ("Altura del río Paraguay en Formosa, pronóstico a 14 días y mapa por barrios. "
                   "Es una estimación personal, no oficial. Emergencias: 103 y 106.\n")
TIPOS = {"historico": "histórico", "oficial": "oficial", "referencia": "referencia",
         "estimado": "estimado", "sin_dato": "sin dato"}


def cargar_referencias():
    """Alturas de referencia (referencias.json). Solo se muestran: no entran en el pronóstico."""
    f = BASE / "referencias.json"
    return json.loads(f.read_text())["referencias"] if f.exists() else []


REFERENCIAS = cargar_referencias()
CRECIDA_1983 = next((r["altura"] for r in REFERENCIAS if r["id"] == "c83"), 10.73)
DIAS = ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"]
MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
         "septiembre", "octubre", "noviembre", "diciembre"]

AZUL = "#257de0"
ESTADOS = {  # estado: (color, color del texto sobre el color, icono, etiqueta de hoy, texto en los días del pronóstico)
    "normal": ("#0aac23", "#ffffff", "✓", "Por debajo de alerta", "por debajo de alerta"),
    "alerta": ("#fbb315", "#0b0b0b", "!", "Nivel de alerta", "sobre el nivel de alerta"),
    "evacuacion": ("#dc3c3d", "#ffffff", "!", "Supera evacuación", "sobre el nivel de evacuación"),
    "c83": ("#8e1b1c", "#ffffff", "!", "Récord histórico", "sobre el récord de 1983"),
    # "al tope" y no "supera": 11,70 m es el valor oficial más bajo, hay fuentes que dan 12 m
    "defensa": ("#4a0d2b", "#ffffff", "!", "Al tope de la defensa", "al tope de la defensa"),
}

# Declaración oficial de emergencia o desastre que incluya a la ciudad de Formosa. Se carga a mano,
# después de verificar la fuente, con las palabras de la norma. None: el cartel no aparece. Ejemplo:
# {"texto": "Emergencia hídrica declarada", "organismo": "Municipalidad de Formosa",
#  "fecha": "2026-12-28", "url": "https://...", "hasta": "2027-03-28"}   ("hasta" es opcional)
DECLARACION = None


def _d(s):
    return datetime.strptime(s[:10], "%Y-%m-%d")


def _corta(s):
    d = _d(s)
    return f"{DIAS[d.weekday()]} {d.day}/{d.month}"


def _larga(s):
    d = _d(s)
    nombres = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
    return f"el {nombres[d.weekday()]} {d.day} de {MESES[d.month - 1]}"


def _m(v):
    return f"{v:.2f}".replace(".", ",")


def _dm(s):
    d = _d(s)
    return f"{d.day}/{d.month}"


def prob_superar(pron, altura, hasta_k, taus=TAUS):
    """Probabilidad aproximada de que el río pase `altura` algún día hasta `hasta_k`: la mayor de
    las probabilidades diarias, interpoladas entre los cuantiles del pronóstico (que salen de los
    errores del pronóstico en situaciones parecidas del pasado). Por fuera de los cuantiles 5 y 95
    se devuelve 0,025 o 0,975 (se muestran como "menos de 5 %" y "más de 95 %")."""
    mejor = None
    for p in pron:
        q = p.get("cuantiles")
        if p["k"] > hasta_k or not q:
            continue
        if altura <= q[0]:
            pr = 0.975
        elif altura >= q[-1]:
            pr = 0.025
        else:  # cuantiles repetidos (banda recortada): se separan apenas para interpolar
            pr = 1 - float(np.interp(altura, np.array(q) + np.arange(len(q)) * 1e-6, taus))
        mejor = pr if mejor is None else max(mejor, pr)
    return mejor


def pct(pr):
    if pr is None:
        return "sin dato"
    if pr < 0.05:
        return "menos de 5 %"
    if pr > 0.95:
        return "más de 95 %"
    return f"{int(round(pr * 20)) * 5} %"


def referencias(s, f0):
    """Cada referencia con lo que muestra la página: si ya se superó, probabilidad de superarla en
    3, 7 y 14 días (si la altura no es demasiado incierta) y fecha en que la alcanzaría el central."""
    pron = s["pronostico"]
    taus = s.get("banda", {}).get("cuantiles", TAUS)
    out = []
    for r in REFERENCIAS:
        h = r.get("altura")
        x = {k: r.get(k) for k in ("id", "nombre", "corto", "altura", "tipo", "incertidumbre", "visible",
                                   "color", "texto", "fuentes")}
        x["ya_superada"] = h is not None and f0 > h
        x["prob"] = None
        x["fecha_central"] = None
        if h is not None and not x["ya_superada"]:
            cruce = next((p["fecha"] for p in pron if p["central"] >= h), None)
            x["fecha_central"] = cruce
            if (r.get("incertidumbre") or 0) <= 0.5:
                x["prob"] = {str(n): prob_superar(pron, h, n, taus) for n in VENTANAS}
        out.append(x)
    return out


def _pico_de(pron):
    """Para salidas viejas sin "pico": el mismo cálculo que pronostico.pico."""
    cmax = max(p["central"] for p in pron)
    meseta = [p for p in pron if p["central"] >= cmax - 0.10]
    top = max(pron, key=lambda p: p["central"])
    return {"central": cmax, "fecha": top["fecha"], "desde": meseta[0]["fecha"], "hasta": meseta[-1]["fecha"],
            "bajo": max(p["p10"] for p in pron), "alto": max(p["p90"] for p in pron),
            "abierto": meseta[-1]["k"] == pron[-1]["k"]}


def _altura_ref(rid):
    return next((x["altura"] for x in REFERENCIAS if x["id"] == rid and x["altura"] is not None), None)


def estado(v, niv):
    for rid in ("defensa", "c83"):
        h = _altura_ref(rid)
        if h is not None and (v > h if rid == "c83" else v >= h):  # igualar 1983 no es récord
            return rid
    if v >= niv["evacuacion"]:
        return "evacuacion"
    if v >= niv["alerta"]:
        return "alerta"
    return "normal"


def detalle_estado(e, v, niv):
    """Renglón debajo de la etiqueta: respecto de qué altura y por cuánto."""
    def dif(h):
        d = round((v - h) * 100)
        return f"{d} cm" if d < 100 else f"{_m(d / 100)} m"

    if e == "defensa":
        return (f"El río llegó a {_m(_altura_ref('defensa'))} m, la altura oficial más baja del tope de la defensa. "
                "No confirma que el agua haya pasado.")
    if e == "c83":
        h = _altura_ref("c83")
        return f"{dif(h)} por encima de la crecida de 1983 ({_m(h)} m), que era la mayor registrada en Formosa."
    if e == "normal":
        return f"El nivel de alerta es {_m(niv['alerta'])} m."
    h = niv[e]
    nombre = {"alerta": "alerta", "evacuacion": "evacuación"}[e]
    if round((v - h) * 100) == 0:
        return f"Justo en el nivel de {nombre} ({_m(h)} m)."
    return f"{dif(h)} por encima del nivel de {nombre} ({_m(h)} m)."


def cartel_declaracion(hoy, d=None):
    """Cartel de la declaración oficial. Vacío si no hay, si venció o si le falta algún dato."""
    d = d or DECLARACION
    if not d:
        return ""
    if not all(d.get(k) for k in ("texto", "organismo", "fecha", "url")) or not d["url"].startswith("https://"):
        print("declaración oficial incompleta: no se muestra")
        return ""
    if d.get("hasta") and hoy > d["hasta"]:
        return ""
    f = _d(d["fecha"])
    return (f'<p class="decl"><b>{_esc(d["texto"])}</b> {_esc(d["organismo"])}, {f.day}/{f.month}/{f.year}. '
            f'<a href="{_esc(d["url"])}" target="_blank" rel="noopener">Ver la declaración</a></p>')


def lectura(s, puerto="F"):
    """Lo que se muestra como altura actual: (altura medida, hora, cambio en 24 h en m). Es la
    lectura de Prefectura sin ajustes. Si hoy no hubo lectura, el valor diario del INA, sin hora."""
    x = (s.get("lecturas") or {}).get(puerto)
    if x:
        return x["valor"], x["medido_en"][11:16].lstrip("0").replace(":00", "") or "0", x["var_24h"]
    return s["actual"][puerto], None, None


def resumen(s):
    """Todo lo que muestra la página, ya en palabras."""
    niv = s["niveles"]
    obs = [o for o in s["observado"] if o.get("F") is not None]
    hoy, ayer = obs[-1], obs[-2]
    pron = s["pronostico"]
    f0, hora, var = lectura(s)  # lo medido
    base = s["actual"]["F"]     # de donde parte el pronóstico (valor diario del INA)
    cambio = round((base - ayer["F"] if var is None else var) * 100)
    pk = s.get("pico") or _pico_de(pron)

    lapso = "el último día" if var is None else "las últimas 24 horas"
    if cambio >= 3:
        tend = f"Subió {cambio} cm en {lapso}."
    elif cambio <= -3:
        tend = f"Bajó {-cambio} cm en {lapso}."
    else:
        tend = f"Se mantuvo estable en {lapso}."

    partes = []
    cruce = s["cruces"].get("evacuacion_central")
    if f0 < niv["evacuacion"] and cruce:
        partes.append(f"supere la cota de evacuación ({_m(niv['evacuacion'])} m) {_larga(cruce)}")
    refs = referencias(s, f0)
    # próximo riesgo que alcanza el pronóstico central (el primero que todavía no se superó)
    prox = min((x for x in refs if x["fecha_central"]), key=lambda x: x["altura"], default=None)
    if f0 >= niv["evacuacion"] and prox:
        nombre = {"c83": "la crecida de 1983", "defensa": "la altura de la defensa"}.get(prox["id"], prox["nombre"])
        partes.append(f"supere {nombre} ({_m(prox['altura'])} m) {_larga(prox['fecha_central'])}")
    if pk["central"] > base + 0.05:
        rango = (f"de entre {_m(pk['bajo'])} y {_m(pk['alto'])} m "
                 f"(lo más probable, unos {_m(pk['central'])} m)")
        if pk["abierto"]:
            partes.append(f"siga alto o subiendo por lo menos hasta {_larga(pk['hasta'])}, con un máximo {rango}")
        elif pk["desde"] == pk["hasta"]:
            partes.append(f"llegue a un máximo {rango} alrededor {_larga(pk['fecha']).replace('el ', 'del ', 1)}")
        else:
            partes.append(f"llegue a un máximo {rango} entre {_larga(pk['desde'])} y {_larga(pk['hasta'])}")
    if partes:
        frase = tend + " Se espera que " + " y que ".join(partes) + "."
    else:
        frase = tend + " No se esperan subas importantes en las próximas dos semanas."

    gen = datetime.fromisoformat(s["generado"]) - timedelta(hours=3)  # la corrida guarda hora UTC
    return {
        "hoy": hoy["fecha"], "f0": f0, "hora": hora, "base": base, "cambio_cm": cambio,
        "lapso": "desde ayer" if var is None else "en 24 horas", "estado": estado(f0, niv),
        "frase": frase, "manana": pron[0], "semana": pron[6], "pico": pk, "refs": refs,
        "actualizado": f"{DIAS[gen.weekday()]} {gen.day}/{gen.month} a las {gen:%H:%M}",
        "niveles": niv,
    }


def comparacion(s, r, hist):
    """Compara la altura de hoy con lo que pronosticó la corrida anterior para hoy,
    y el máximo esperado de hoy con el de esa corrida."""
    import pandas as pd
    hist = Path(hist)
    if not hist.exists():
        return None
    h = pd.read_csv(hist)
    prev = h[h.ultimo_dato < r["hoy"]].sort_values("ultimo_dato")
    if prev.empty:
        return None
    p = prev.iloc[-1]
    k = (_d(r["hoy"]) - _d(p["ultimo_dato"])).days
    col = f"X+{k}" if pd.notna(p.get(f"X+{k}")) else f"F+{k}"
    if k < 1 or pd.isna(p.get(col)):
        return None
    esperado = float(p[col])
    # el pronóstico está en la escala del INA: se compara con el dato de hoy en esa misma escala
    dif = round((r["base"] - esperado) * 100)
    picos = [float(p[c]) for c in p.index if c.startswith("X+") and pd.notna(p[c])] or \
            [float(p[c]) for c in p.index if c.startswith("F+") and pd.notna(p[c])]
    pico_ant = max(picos) if picos else None
    cuando = "ayer" if k == 1 else f"hace {k} días"
    sube = r["cambio_cm"] > 0
    if abs(dif) <= 5:
        clave, titulo = "igual", "Como se esperaba"
    elif dif > 0:
        clave, titulo = "mas", ("Sube más rápido de lo previsto" if sube else "Baja más lento de lo previsto")
    else:
        clave, titulo = "menos", ("Sube más lento de lo previsto" if sube else "Baja más rápido de lo previsto")
    txt = (f"El pronóstico de {cuando} esperaba {_m(esperado)} m para hoy y el valor del día, en la misma escala, es {_m(r['base'])} m"
           + ("." if dif == 0 else f" ({abs(dif)} cm {'más' if dif > 0 else 'menos'}).")
           )
    if pico_ant is not None:
        dp = round((r["pico"]["central"] - pico_ant) * 100)  # máximo del central, como en el historial
        if dp >= 5:
            txt += f" Con los datos nuevos, el máximo esperado sube de {_m(pico_ant)} a {_m(r['pico']['central'])} m."
        elif dp <= -5:
            txt += f" Con los datos nuevos, el máximo esperado baja de {_m(pico_ant)} a {_m(r['pico']['central'])} m."
        else:
            txt += f" El máximo esperado se mantiene en unos {_m(r['pico']['central'])} m."
    corto = titulo if clave == "igual" else f"{titulo} ({'+' if dif > 0 else '−'}{abs(dif)} cm)"
    return {"clave": clave, "titulo": titulo, "texto": txt, "corto": corto, "dif_cm": dif,
            "icono": {"igual": "=", "mas": "▲", "menos": "▼"}[clave]}


def nota_escala(r):
    """Aclara la diferencia entre la lectura mostrada y el valor del que parte el pronóstico."""
    if r["hora"] is None:
        return "Hoy no hay lectura de Prefectura disponible: es el valor diario que publica el INA."
    dif = round((r["base"] - r["f0"]) * 100)
    if dif == 0:
        return "Es la lectura de Prefectura, sin ajustes."
    return (f"Es la lectura de Prefectura, sin ajustes. El pronóstico usa la escala diaria del INA, que hoy "
            f"da {_m(r['base'])} m ({abs(dif)} cm {'más' if dif > 0 else 'menos'}): no toda la diferencia "
            "con los días que siguen es crecida.")


# ---------------------------------------------------------------- página
def _etiqueta_pico(pk):
    if pk["abierto"]:
        return f"Pico: {_dm(pk['desde'])} o después"
    if pk["desde"] == pk["hasta"]:
        return f"Pico esperado ({_dm(pk['fecha'])})"
    return f"Pico esperado ({_dm(pk['desde'])} al {_dm(pk['hasta'])})"


def cuando(r):
    """Día y hora de la lectura mostrada."""
    return _corta(r["hoy"]) + (f", {r['hora']} h" if r["hora"] else "")


def _esc(t):
    return (t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;"))


# Alturas que se destacan arriba de todo, con su probabilidad de superarlas: (id, nombre)
DESTACADAS = [("c83", "Crecida de 1983"), ("defensa", "Altura de la defensa")]


def linea_destacada(r, rid, nombre):
    c = next((x for x in r["refs"] if x["id"] == rid and x["altura"] is not None), None)
    if not c:
        return ""
    alt = f'<b>{nombre} ({_m(c["altura"])} m)</b>'
    if c["ya_superada"]:
        return f"<li>{alt}: ya superada.</li>"
    if not c["prob"]:
        return ""
    fecha = (f'el pronóstico más probable la supera el {_corta(c["fecha_central"])}' if c["fecha_central"]
             else "el pronóstico más probable no llega en 2 semanas")
    return (f'<li>{alt}: {fecha}. Probabilidad de superarla en 7 días <b>{pct(c["prob"]["7"])}</b> '
            f'y en 2 semanas <b>{pct(c["prob"]["14"])}</b>.</li>')


def proximos_riesgos(r):
    """Recuadro con las alturas que vienen: crecida de 1983 y coronamiento de la defensa."""
    filas = "".join(linea_destacada(r, rid, nombre) for rid, nombre in DESTACADAS)
    return f'<div class="p83"><b>Próximos riesgos</b><ul>{filas}</ul></div>' if filas else ""


def _num(v):
    """Dos cifras significativas, con coma."""
    return f"{v:.2g}".replace(".", ",")


def aviso_cateura(r):
    """Recuadro de Cateura. Vacío salvo que el río haya llegado a las piletas (ver cateura.py)."""
    c = r.get("cateura")
    if not c:
        return ""
    if c["nivel"] == "confirmado":
        f = c["fuente"]
        titulo = "Derrame de lixiviados en Cateura"
        que = f'Lo confirmó <a href="{_esc(f["url"])}" target="_blank" rel="noopener">{_esc(f["fuente"])}</a>.'
    else:
        titulo = ("El río podría estar entrando a las piletas de Cateura" if c["nivel"] == "supera"
                  else "El río llegó a las piletas de Cateura")
        que = (f'En Asunción el río alcanzó {_m(c["altura"])} m, la altura '
               + ("del borde" if c["nivel"] == "supera" else "de la base")
               + " de las piletas con líquido de basura (lixiviado). Es un cálculo por alturas: "
                 "no confirma que haya un derrame.")
    desde, hasta = c["llega_desde"], c["llega_hasta"]
    cuando = ("ya pudo haber llegado" if r["hoy"] >= hasta else
              f"puede llegar entre {_larga(desde)} y {_larga(hasta)}" if r["hoy"] < desde else
              f"puede estar llegando, hasta {_larga(hasta)}")
    d0, d1 = c["dilucion"]
    cr, dqo = c["cromo_mg_l"], c["dqo_mg_l"]
    miles = lambda n: f"{int(round(n, -2)):,}".replace(",", ".")
    fuentes = " · ".join(f'<a href="{_esc(u)}" target="_blank" rel="noopener">{_esc(t)}</a>' for t, u in cateura.FUENTES)
    return (
        f'<div class="cat" id="cateura" role="alert"><b class="ct">{titulo}</b><p>{que}</p><ul>'
        f'<li><b>Cuándo llegaría a Formosa:</b> el agua tarda de {_num(c["dias_viaje"][0])} a {_num(c["dias_viaje"][1])} días; {cuando}.</li>'
        "<li><b>Qué traería:</b> materia orgánica, compuestos de nitrógeno (amonio), sales y metales pesados como cromo.</li>"
        f"<li><b>Cuánto, si se vaciara toda la pileta</b> (120 millones de litros, dato de 2015): 1 parte de lixiviado cada "
        f"{miles(d1)} de río si se vuelca en un día y se mezcla bien, o cada {miles(d0)} en el peor caso calculado. Sumaría de "
        f"{_num(cr[0] * 1000)} a {_num(cr[1] * 1000)} microgramos de cromo por litro (el límite para agua potable es "
        f"{_num(cateura.CROMO_LIMITE * 1000)}) y de {_num(dqo[0])} a {_num(dqo[1])} mg/L de demanda química de oxígeno. "
        "No hay datos para calcular amonio, otros metales ni bacterias.</li>"
        "<li><b>Qué hacer:</b> no tocar ni usar agua del río o de la inundación, que además puede traer cloacas. "
        "Para el agua de la canilla, seguí los avisos de Aguas de Formosa.</li></ul>"
        f'<p class="cf">Estimación propia, no oficial. Fuentes: {fuentes}</p></div>')


def items_referencias(r):
    out = []
    for x in r["refs"]:
        h = x["altura"]
        unc = x.get("incertidumbre")
        alt = ("sin altura" if h is None else
               (f"≈ {_m(h)} m" if x["tipo"] == "estimado" else f"{_m(h)} m")
               + (f' <small>± {_m(unc).rstrip("0").rstrip(",")}</small>' if unc else ""))
        boton = (f'<div class="rb"><span class="ln" aria-hidden="true"'
                 + (f' style="background:{x["color"]}"' if h is not None else "") + '></span>'
                 f'<span class="rn">{_esc(x["nombre"])}<span class="rt">{TIPOS[x["tipo"]]}</span></span>'
                 f'<span class="ra">{alt}</span></div>')
        if h is None:
            linea = ""
        elif x["ya_superada"]:
            linea = f'<p class="rp"><b>Ya superada</b>: hoy el río está en {_m(r["f0"])} m.</p>'
        elif x["prob"]:
            linea = ('<p class="rp">Probabilidad de superarla: '
                     + " · ".join(f'en {n} días <b>{pct(x["prob"][str(n)])}</b>' for n in VENTANAS) + "</p>")
        elif x["fecha_central"]:
            linea = (f'<p class="rp">Con el pronóstico más probable, el río llegaría a esa altura '
                     f'el {_corta(x["fecha_central"])}.</p>')
        else:
            linea = '<p class="rp">El pronóstico más probable no llega a esa altura en 2 semanas.</p>'
        fuentes = " · ".join(f'<a href="{_esc(f["url"])}" target="_blank" rel="noopener">{_esc(f["texto"])}</a>'
                             for f in x.get("fuentes") or [])
        out.append(f'<li>{boton}{linea}<p class="rx">{_esc(x["texto"])}</p>'
                   + (f'<p class="rf">Fuentes: {fuentes}</p>' if fuentes else "") + "</li>")
    return "\n".join(out)


def anchos(pron):
    """Ancho del rango 10-90 a 1, 7 y 14 días, para el nivel de confianza del pie."""
    d = {p["k"]: p["p90"] - p["p10"] for p in pron}
    return f"{_m(d[1])} m para mañana, {_m(d[7])} m a 7 días y {_m(d[14])} m a 14 días"


def _escalones(niv):
    """[(estado, altura)] de mayor a menor."""
    alt = {"alerta": niv["alerta"], "evacuacion": niv["evacuacion"], "c83": _altura_ref("c83"), "defensa": _altura_ref("defensa")}
    return sorted(((e, h) for e, h in alt.items() if h is not None), key=lambda x: -x[1])


SIGNIFICADO = {
    "alerta": "Nivel de alerta: el río está alto y hay que estar atentos.",
    "evacuacion": "Nivel de evacuación: desde esta altura empiezan las evacuaciones en las zonas bajas.",
    "c83": "Crecida de 1983, la mayor registrada en Formosa antes de la actual. Por encima es récord histórico.",
    "defensa": "Tope de la defensa, según el valor oficial más bajo (otras fuentes dan 12 m). Desde acá el agua podría pasar por encima.",
}


def items_niveles(r):
    out = []
    for e, h in reversed(_escalones(r["niveles"])):
        if e == "alerta" and r["f0"] >= r["niveles"]["evacuacion"]:
            continue  # ya quedó atrás
        ya = " <b>Ya se superó.</b>" if r["f0"] > h else ""
        out.append(f'<dt><span class="sw" style="background:{ESTADOS[e][0]}"></span>{_m(h)} m</dt><dd>{SIGNIFICADO[e]}{ya}</dd>')
    return "\n    ".join(out)


def html(s, path, r):
    obs = [{"f": o["fecha"], "v": o["F"]} for o in s["observado"][-15:] if o.get("F") is not None]
    obs[-1]["v"] = r["f0"]  # hoy, la lectura; los días anteriores, el valor diario del INA
    pron = [{"f": p["fecha"], "v": p["central"], "a": p["p10"], "b": p["p90"]} for p in s["pronostico"]]
    refs = [{"id": x["id"], "n": x["corto"], "v": x["altura"], "c": x["color"], "on": x["visible"],
             "e": x["tipo"] == "estimado"} for x in r["refs"] if x["altura"] is not None]
    datos = {"obs": obs, "pron": pron, "niv": s["niveles"], "refs": refs,
             "est": [[h + 0.001 if e == "c83" else h, ESTADOS[e][4]] for e, h in _escalones(s["niveles"])],
             "est0": ESTADOS["normal"][4]}
    col, tinta, icono, etiqueta, _ = ESTADOS[r["estado"]]
    if r["estado"] == "evacuacion" and r["f0"] == r["niveles"]["evacuacion"]:
        etiqueta = "Nivel de evacuación"  # justo en la marca: todavía no la supera
    m, w, pk = r["manana"], r["semana"], r["pico"]
    signo = "+" if r["cambio_cm"] > 0 else ""

    filas = []
    prev = r["base"]  # el cambio de mañana se mide en la escala del pronóstico
    for p in s["pronostico"]:
        e = estado(p["central"], s["niveles"])
        d = round((p["central"] - prev) * 100)
        prev = p["central"]
        flecha = "▲" if d > 0 else ("▼" if d < 0 else "＝")
        filas.append(
            f'<li><span class="dia">{_corta(p["fecha"])}</span>'
            f'<span class="pt" style="background:{ESTADOS[e][0]}" title="{ESTADOS[e][4]}"></span>'
            f'<span class="val">{_m(p["central"])} m</span>'
            f'<span class="dif">{flecha} {abs(d)} cm</span>'
            f'<span class="rng">{_m(p["p10"])} a {_m(p["p90"])}</span></li>')

    titulo = f"Pronóstico no oficial · Río Paraguay en Formosa: {_m(r['f0'])} m"
    # Vista previa de WhatsApp: se reenvía sin contexto, así que va sin máximos ni probabilidades
    # (están en la página, con su rango y su explicación).
    desc = (f"Hoy {_m(r['f0'])} m ({cuando(r)}) · mañana {_m(m['central'])} m. "
            + ("Aviso por Cateura. " if r.get("cateura") else "")
            + "Pronóstico a 14 días y mapa por barrios. Estimación personal, no oficial.")
    version = s["generado"].replace(":", "").replace("-", "")

    pagina = PLANTILLA
    for k, v in {
        "__TITULO__": titulo, "__DESC__": _esc(desc), "__URL__": URL_PUBLICA,
        "__COMPARTIR__": "https://wa.me/?text=" + quote(TEXTO_COMPARTIR + URL_PUBLICA),
        "__IMG__": f"{URL_PUBLICA}tarjeta.png?v={version}",
        "__COLOR__": col, "__TINTA__": tinta, "__ICONO__": icono, "__ETIQUETA__": etiqueta,
        "__DETALLE__": detalle_estado(r["estado"], r["f0"], r["niveles"]),
        "__DECLARACION__": cartel_declaracion(r["hoy"]),
        "__HOY__": _m(r["f0"]), "__FECHA_HOY__": cuando(r), "__ESCALA__": nota_escala(r),
        "__CAMBIO__": f"{signo}{r['cambio_cm']} cm {r['lapso']}",
        "__FRASE__": r["frase"],
        "__P83__": proximos_riesgos(r),
        "__CATEURA__": aviso_cateura(r),
        "__COMP__": (f'<div class="comp {r["comp"]["clave"]}"><b><i aria-hidden="true">{r["comp"]["icono"]}</i>'
                     f'{r["comp"]["titulo"]}</b><p>{r["comp"]["texto"]}</p></div>') if r.get("comp") else "",
        "__MANANA__": _m(m["central"]), "__MANANA_RNG__": f"{_m(m['p10'])} a {_m(m['p90'])}",
        "__SEMANA__": _m(w["central"]), "__SEMANA_LBL__": _corta(w["fecha"]),
        "__SEMANA_RNG__": f"{_m(w['p10'])} a {_m(w['p90'])}",
        "__PICO__": _m(pk["central"]), "__PICO_LBL__": _etiqueta_pico(pk),
        "__PICO_RNG__": f"{_m(pk['bajo'])} a {_m(pk['alto'])}",
        "__FILAS__": "\n".join(filas),
        "__REFS__": items_referencias(r),
        "__ANCHOS__": anchos(s["pronostico"]),
        "__NIVELES__": items_niveles(r),
        "__ACTUALIZADO__": r["actualizado"],
        "__DATOS__": json.dumps(datos, ensure_ascii=False),
    }.items():
        pagina = pagina.replace(k, v)
    Path(path).write_text(pagina)


# ---------------------------------------------------------------- tarjeta para WhatsApp
def tarjeta(s, path, r):
    col, tinta, icono, etiqueta, _ = ESTADOS[r["estado"]]
    if r["estado"] == "evacuacion" and r["f0"] == r["niveles"]["evacuacion"]:
        etiqueta = "Nivel de evacuación"  # justo en la marca: todavía no la supera
    fig = plt.figure(figsize=(12, 6.3), dpi=100)
    fig.patch.set_facecolor("#ffffff")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(0, 1200)
    ax.set_ylim(630, 0)

    ax.text(60, 70, "Río Paraguay en Formosa", fontsize=30, weight="bold", color="#0b0b0b", va="center")
    ax.text(60, 112, f"Pronóstico no oficial · actualizado el {r['actualizado']}", fontsize=17,
            color="#5c5c5c", va="center")
    ancho = max(230, 80 + 15 * len(etiqueta))
    ax.add_patch(FancyBboxPatch((60, 150), ancho, 50, boxstyle="round,pad=0,rounding_size=25",
                                fc=col, ec="none"))
    ax.text(60 + ancho / 2, 176, f"{icono}  {etiqueta}", fontsize=21, weight="bold", color=tinta, ha="center", va="center")
    ax.text(52, 290, f"{_m(r['f0'])} m", fontsize=88, weight="bold", color="#0b0b0b", va="center")
    signo = "+" if r["cambio_cm"] > 0 else ""
    ax.text(62, 386, f"{signo}{r['cambio_cm']} cm {r['lapso']} · Prefectura, {cuando(r)}" if r["hora"] else
            f"{signo}{r['cambio_cm']} cm desde ayer", fontsize=20, color="#3d3d3d", va="center")
    if r.get("comp"):
        ax.text(62, 426, f"{r['comp']['icono']} {r['comp']['corto']}", fontsize=20, weight="bold",
                color="#1a5fb0", va="center")

    m, pk = r["manana"], r["pico"]
    for i, (t, v, sub) in enumerate([
        ("Mañana", f"{_m(m['central'])} m", _corta(m["fecha"])),
        (_etiqueta_pico(pk), f"≈ {_m(pk['central'])} m", f"entre {_m(pk['bajo'])} y {_m(pk['alto'])} m"),
    ]):
        y = 475
        x = 60 + i * 330
        ax.text(x, y, t, fontsize=18, color="#5c5c5c", va="center")
        ax.text(x, y + 45, v, fontsize=36, weight="bold", color="#0b0b0b", va="center")
        ax.text(x, y + 85, sub, fontsize=17, color="#5c5c5c", va="center")

    # mini gráfico a la derecha
    g = fig.add_axes([0.62, 0.12, 0.35, 0.62])
    obs = [o for o in s["observado"][-15:] if o.get("F") is not None]
    xo = list(range(-len(obs) + 1, 1))
    yo = [o["F"] for o in obs[:-1]] + [r["f0"]]
    pr = s["pronostico"]
    xp = [0] + [p["k"] for p in pr]
    yp = [r["f0"]] + [p["central"] for p in pr]
    g.fill_between(xp, [r["f0"]] + [p["p10"] for p in pr], [r["f0"]] + [p["p90"] for p in pr],
                   color=AZUL, alpha=0.15, lw=0)
    g.plot(xo, yo, color=AZUL, lw=3.5, solid_capstyle="round")
    g.plot(xp, yp, color=AZUL, lw=3.5, ls=(0, (2, 1.4)))
    niv = s["niveles"]
    lo = min(yo + [p["p10"] for p in pr]) - 0.3
    defensa = next((x for x in r["refs"] if x["id"] == "defensa" and x["altura"]), None)
    # con el río por encima de 8,30 m, alerta y evacuación ya quedaron atrás: solo los próximos riesgos
    bajas = [] if r["f0"] >= niv["evacuacion"] else [(niv["alerta"], "#a06d00", "Alerta", "-"),
                                                     (niv["evacuacion"], "#dc3c3d", "Evacuación", "-")]
    lineas = bajas + [(CRECIDA_1983, "#5c5c5c", "1983", "--")]
    if defensa:
        lineas.append((defensa["altura"], defensa["color"], "Defensa", "--"))
    hi = max([v + 0.2 for v, *_ in lineas] + [max(p["p90"] for p in pr)]) + 0.25
    for v, c, t, ls in lineas:
        g.axhline(v, color=c, lw=1.6, ls=ls)
        g.text(xo[0], v + 0.06, f"{t} {_m(v)}", color=c, fontsize=13, va="bottom")
    g.axvline(0, color="#8a8a8a", lw=1, ls=":")
    g.text(0.3, lo + 0.08, "hoy", color="#5c5c5c", fontsize=13)
    g.set_ylim(lo, hi)
    g.set_xlim(xo[0], xp[-1])
    g.set_xticks([])
    g.tick_params(axis="y", labelsize=13, colors="#5c5c5c", length=0)
    g.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: _m(v).rstrip("0").rstrip(",")))
    for sp in g.spines.values():
        sp.set_visible(False)
    g.grid(axis="y", color="#e7e7e7", lw=1)
    g.set_axisbelow(True)
    fig.text(0.62, 0.79, "Últimos 15 días y próximas 2 semanas", fontsize=15, color="#3d3d3d")
    fig.savefig(path, dpi=100)
    plt.close(fig)


def _cateura(s, revisar=cateura.aviso):
    try:
        import modelo
        return revisar(modelo._asuncion(), s["ultimo_dato"])
    except Exception as e:  # no puede frenar la publicación de la página
        print("no se pudo revisar Cateura:", e)
        return None


def generar(s, carpeta, hist=None):
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    r = resumen(s)
    r["comp"] = comparacion(s, r, hist or Path(__file__).parent / "salida" / "historial.csv")
    r["cateura"] = _cateura(s)
    html(s, carpeta / "index.html", r)
    tarjeta(s, carpeta / "tarjeta.png", r)
    (carpeta / "referencias.json").write_text(json.dumps(
        {"generado": s["generado"], "altura_hoy": r["f0"], "hora_lectura": r["hora"], "altura_escala_ina": r["base"], "cateura": r["cateura"],
         "cateura_previo": _cateura(s, cateura.previo),  # solo para la notificación, no va en la página
         "nota": "probabilidad de superar cada altura en algún día de los próximos 3, 7 y 14 días (aproximada)",
         "referencias": [{k: x[k] for k in ("id", "nombre", "altura", "tipo", "incertidumbre", "ya_superada",
                                            "prob", "fecha_central")} for x in r["refs"]]},
        ensure_ascii=False, indent=1))
    # sin robots.txt: en un sitio de proyecto de GitHub Pages no tendría efecto
    (carpeta / "robots.txt").unlink(missing_ok=True)
    return r


PLANTILLA = (Path(__file__).parent / "plantilla_familia.html").read_text() if (
    Path(__file__).parent / "plantilla_familia.html").exists() else ""

if __name__ == "__main__":
    base = Path(__file__).parent
    PLANTILLA = (base / "plantilla_familia.html").read_text()
    print(generar(json.load(open(base / "salida" / "pronostico.json")), base / "publico"))
