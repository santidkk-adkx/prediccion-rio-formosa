"""Publica en X un resumen corto de cada pronóstico nuevo.

Uso:
    python3 publicar_x.py --estado RUTA/x_ultimo.json            # publica si hay pronóstico nuevo
    python3 publicar_x.py --estado RUTA/x_ultimo.json --prueba   # solo muestra el texto

Lee salida/pronostico.json. Publica solo si su campo "generado" es distinto del último publicado
(guardado en el archivo de estado), así no repite el mismo posteo.

Credenciales (OAuth 1.0a de la app de X, permiso de lectura y escritura), como variables de entorno:
    X_API_KEY, X_API_SECRET, X_ACCESS_TOKEN, X_ACCESS_SECRET
Sin ellas no publica y termina sin error (código 0), avisando por pantalla.

El posteo no lleva link (en X un posteo con link cuesta mucho más): el link va en la bio de la cuenta.
"""
import argparse
import base64
import hashlib
import hmac
import json
import os
import secrets
import sys
import time
import urllib.parse
from pathlib import Path

import requests

import familia

BASE = Path(__file__).parent
URL_POST = "https://api.x.com/2/tweets"
CLAVES = ("X_API_KEY", "X_API_SECRET", "X_ACCESS_TOKEN", "X_ACCESS_SECRET")
ICONO = {"normal": "🟢", "alerta": "🟡", "evacuacion": "🔴"}
ETIQUETA = {"normal": "normal", "alerta": "nivel de alerta", "evacuacion": "nivel de evacuación"}


def _rango(p):
    return f"{familia._m(p['p10'])} a {familia._m(p['p90'])}"


def texto(s):
    """El posteo, en castellano y por debajo de los 280 caracteres de X."""
    r = familia.resumen(s)
    est = r["estado"]
    c = r["cambio_cm"]
    cambio = f"+{c} cm" if c > 0 else (f"{c} cm" if c < 0 else "sin cambios")
    man, sem, pk = r["manana"], r["semana"], r["pico"]
    lineas = [
        f"🌊 Río Paraguay en Formosa · {familia._dm(r['hoy'])}",
        f"Hoy: {familia._m(r['f0'])} m ({cambio} en 24 h) {ICONO[est]} {ETIQUETA[est]}",
        f"Mañana: ~{familia._m(man['central'])} m ({_rango(man)})",
        f"En 7 días: ~{familia._m(sem['central'])} m ({_rango(sem)})",
    ]
    if pk["central"] > r["f0"] + 0.05:
        cuando = f"después del {familia._dm(pk['hasta'])}" if pk["abierto"] else f"hacia el {familia._dm(pk['fecha'])}"
        lineas.append(f"Máximo esperado: ~{familia._m(pk['central'])} m {cuando}")
    lineas.append("⚠️ Estimación no oficial. Seguí a Defensa Civil (103) y Prefectura (106).")
    t = "\n".join(lineas)
    if _largo_x(t) > 280:  # por las dudas: se saca la línea del máximo
        t = "\n".join(l for l in lineas if not l.startswith("Máximo"))
    return t


def _largo_x(t):
    """Largo como lo cuenta X: los emojis y otros caracteres fuera del rango latino valen 2."""
    return sum(1 if ord(ch) <= 0x10FF else 2 for ch in t)


def _q(v):
    return urllib.parse.quote(str(v), safe="~")


def _firma_oauth1(metodo, url, claves):
    """Encabezado Authorization OAuth 1.0a (HMAC-SHA1). El cuerpo JSON no entra en la firma."""
    o = {
        "oauth_consumer_key": claves["X_API_KEY"],
        "oauth_nonce": secrets.token_hex(16),
        "oauth_signature_method": "HMAC-SHA1",
        "oauth_timestamp": str(int(time.time())),
        "oauth_token": claves["X_ACCESS_TOKEN"],
        "oauth_version": "1.0",
    }
    params = "&".join(f"{_q(k)}={_q(v)}" for k, v in sorted(o.items()))
    base = "&".join([metodo.upper(), _q(url), _q(params)])
    llave = f"{_q(claves['X_API_SECRET'])}&{_q(claves['X_ACCESS_SECRET'])}"
    o["oauth_signature"] = base64.b64encode(
        hmac.new(llave.encode(), base.encode(), hashlib.sha1).digest()).decode()
    return "OAuth " + ", ".join(f'{_q(k)}="{_q(v)}"' for k, v in sorted(o.items()))


def publicar(t, claves):
    r = requests.post(URL_POST, json={"text": t}, timeout=30,
                      headers={"Authorization": _firma_oauth1("POST", URL_POST, claves)})
    if r.status_code >= 300:
        raise RuntimeError(f"X respondió {r.status_code}: {r.text[:300]}")
    return r.json()["data"]["id"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--estado", required=True, help="archivo JSON con el último pronóstico publicado")
    ap.add_argument("--salida", default=str(BASE / "salida" / "pronostico.json"))
    ap.add_argument("--prueba", action="store_true", help="solo mostrar el texto, sin publicar")
    a = ap.parse_args()

    s = json.load(open(a.salida))
    t = texto(s)
    print(t)
    print(f"[{_largo_x(t)} caracteres para X]")
    if a.prueba:
        return 0

    estado = Path(a.estado)
    previo = json.loads(estado.read_text()) if estado.exists() else {}
    if previo.get("generado") == s["generado"]:
        print("Este pronóstico ya se publicó: no se publica de nuevo.")
        return 0
    claves = {k: os.environ.get(k) for k in CLAVES}
    if not all(claves.values()):
        print("Faltan credenciales de X (" + ", ".join(k for k, v in claves.items() if not v) + "): no se publica.")
        return 0

    pid = publicar(t, claves)
    estado.write_text(json.dumps({"generado": s["generado"], "id": pid}, ensure_ascii=False) + "\n")
    print(f"Publicado: https://x.com/i/status/{pid}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
