"""¿Mejora el pronóstico de Formosa sumar la altura de Pilar (Paraguay, aguas abajo)?

Validación cruzada por años 2006-2025 (como pronostico.validacion), con y sin COLS_PILAR,
en los mismos casos. Significancia: los errores de días seguidos están correlacionados, así que
la unidad es el año: para cada año, diferencia media de error cuadrático (sin − con); prueba t y
de Wilcoxon sobre esas diferencias e intervalo bootstrap por años.

Uso: python experimento_pilar.py   (necesita historia/pilar_dmh.csv)
"""
import numpy as np
import pandas as pd
from scipy import stats

import modelo as M
import pronostico as PR

HORIZ = (1, 3, 7, 14)


def comparar(v0, v1):
    filas = []
    for k in HORIZ:
        a, b = v0[v0.k == k], v1[v1.k == k]
        ix = a.index.intersection(b.index)
        a, b = a.loc[ix], b.loc[ix]
        d = pd.DataFrame({"d": ((a.ens - a.real) ** 2 - (b.ens - b.real) ** 2) * 1e4,
                          "año": a.año, "F": a.F})
        for grupo, g in (("todos", d), ("Formosa > 6,5 m", d[d.F > 6.5])):
            por_año = g.groupby("año").d.mean()
            rng = np.random.default_rng(0)
            bs = [rng.choice(por_año.values, len(por_año)).mean() for _ in range(4000)]
            sel = ix if grupo == "todos" else ix[a.F > 6.5]
            filas.append({
                "k": k, "casos": grupo, "n": len(g), "años": len(por_año),
                "rmse_sin_cm": round(float(np.sqrt(((a.ens - a.real).loc[sel] ** 2).mean()) * 100), 1),
                "rmse_con_cm": round(float(np.sqrt(((b.ens - b.real).loc[sel] ** 2).mean()) * 100), 1),
                "años_que_mejora": int((por_año > 0).sum()),
                "p_t": round(float(stats.ttest_1samp(por_año, 0).pvalue), 3),
                "p_wilcoxon": round(float(stats.wilcoxon(por_año).pvalue), 3),
                "ic95_cm2": np.percentile(bs, [2.5, 97.5]).round(1).tolist(),
            })
    return pd.DataFrame(filas)


if __name__ == "__main__":
    df = M.cargar()
    assert "L" in df, "falta historia/pilar_dmh.csv (correr asuncion_dmh.py pilar)"
    COLS = PR.COLS + M.COLS_CONCEPCION
    v0 = M.validar(df, COLS, horizontes=HORIZ, años=PR.AÑOS_VALIDACION)
    v1 = M.validar(df, COLS + M.COLS_PILAR, horizontes=HORIZ, años=PR.AÑOS_VALIDACION)
    r = comparar(v0, v1)
    pd.set_option("display.width", 200)
    print(r.to_string(index=False))
