# Pronóstico del río Paraguay en Puerto Formosa

> **No oficial.** Proyecto personal, sin relación con el INA, Prefectura Naval Argentina, el SMN, Defensa Civil
> ni ningún organismo público. Las estimaciones pueden equivocarse; para decisiones, seguí los avisos oficiales
> ([INA](https://alerta.ina.gob.ar/), [Prefectura](https://contenidosweb.prefecturanaval.gob.ar/alturas/)).
> Página: <https://santidkk-adkx.github.io/rio-formosa/> · Método y fuentes: <https://santidkk-adkx.github.io/rio-formosa/metodo/>

Modelo propio para pronosticar la altura del río Paraguay en Puerto Formosa a 1–14 días,
con Puerto Pilcomayo (aguas arriba), Corrientes (remanso del Paraná) y lluvias en la cuenca.

```bash
pip install pandas scikit-learn matplotlib h5py eccodes
python3 pronostico.py          # descarga datos, entrena, pronostica y genera salida/
python3 pronostico.py --sin-descarga
```

Tarda unos 4 minutos con 4 núcleos: 1,5 a 2 de descargas y 2,5 de cálculo. Los modelos se entrenan en
paralelo, uno por núcleo (`modelo.en_paralelo`).

Salidas en `salida/`: `pronostico.json`, `pronostico.png`, `index.html` (página interactiva)
`historial.csv` (una fila por día de dato, para medir el acierto a posteriori) y
`rangos_archivo.csv` (rango y probabilidades de cada corrida).

## Datos

| Dato | Fuente | Host |
|---|---|---|
| Alturas diarias de Formosa (serie 57), Pilcomayo (55) y Corrientes (19), 2006–hoy | Prefectura vía API a5 del INA | alerta.ina.gob.ar |
| Última lectura de Prefectura: completa el día que el INA todavía no cargó y, si es de las 18 h o más tarde, reemplaza el valor diario del INA de ese día. Antes se pasa a la escala del INA: en Formosa, donde el valor del INA equivale a la altura de las 18 h, se le suma lo que el río cambia desde la hora de la lectura hasta esa hora, al ritmo de las últimas 24 h (`modelo.diferencia_escala`); en Pilcomayo y Corrientes, la mediana de (valor diario del INA − lectura de Prefectura de la misma hora) en los últimos días, casi 0. Ese valor solo lo usa el modelo (`actual` en `pronostico.json`): la página, la tarjeta, los gráficos y el mapa muestran como altura de hoy la lectura sin ajustes, con su hora (`lecturas`) | Prefectura vía rioalert | rioalert.com.ar |
| Pronóstico oficial del INA para Formosa (para comparar) | INA, calibrado 312 | alerta.ina.gob.ar |
| Lluvia diaria en 7 puntos, 2006–hoy | NASA POWER (PRECTOTCORR) | power.larc.nasa.gov |
| Historia 1988–2005 para entrenar (`historia/historia_1988_2005.csv`): Formosa = escala de Puerto Alberdi (enfrente) − 0,03 m (435 días comparados en 2014–2026: desvío 5 cm, picos de 2014 y 2016 iguales), sin dos tramos dudosos (17–29/7/1996 y noviembre de 2000 a 2005); Pilcomayo y Corrientes de las series históricas del INA; lluvia de NASA POWER en los mismos 7 puntos. Archivo fijo, no se descarga en cada corrida | Dirección de Meteorología e Hidrología del Paraguay, INA, NASA POWER | meteorologia.gov.py |
| Lluvia pronosticada en los 7 puntos (promedio GFS + ECMWF, 16 días, actualizada en cada corrida); también completa los días hasta hoy sin lluvia medida | Open-Meteo | api.open-meteo.com |
| Respaldo de Open-Meteo (si responde error, por ejemplo 429 por el límite de pedidos): GFS 0,5° y ECMWF IFS 0,25° leídos directo de sus datos abiertos, por día argentino, en un cuadrado de ~0,5° alrededor de cada punto; se baja solo el mensaje de lluvia acumulada de cada archivo GRIB2 (necesita `eccodes`). Se archiva como `*_gfs_ecmwf.json` | NOAA y ECMWF, datos abiertos en Google Cloud (copia en AWS) | storage.googleapis.com, noaa-gfs-bdp-pds.s3.amazonaws.com, ecmwf-forecasts.s3.eu-central-1.amazonaws.com |
| Lluvia pronosticada por el WRF 4 km del SMN (72 h, corridas 00/06/12/18 UTC): entra en el promedio de hoy y los 2 días siguientes; se lee solo el bloque de lluvia de cada salida horaria (necesita `h5py`) | SMN, datos abiertos en AWS | smn-ar-wrf.s3.amazonaws.com |
| Respaldo de la lluvia pronosticada: GFS por cuenca | INA, series areales | alerta.ina.gob.ar |
| Altura diaria observada en el puerto de Asunción: serie 1904–2026 fija en `historia/asuncion_dmh.csv` (`asuncion_dmh.py`, 44.881 días) y los últimos 15 días en cada corrida, guardados en `salida/asuncion_observada.csv` | Dirección de Meteorología e Hidrología del Paraguay (datos de la Armada y la ANNP) | meteorologia.gov.py |
| Altura diaria observada en Concepción y Vallemí (Paraguay): series 1985–2026 fijas en `historia/concepcion_dmh.csv` y `historia/vallemi_dmh.csv` (`python3 asuncion_dmh.py concepcion`, `... vallemi`) y los últimos 15 días en cada corrida, en `salida/arriba_observada.csv`. Vallemí solo se archiva | Dirección de Meteorología e Hidrología del Paraguay | meteorologia.gov.py |
| Altura diaria observada en Pilar (Paraguay, aguas abajo de Formosa): serie 1980–2026 fija en `historia/pilar_dmh.csv` (`python3 asuncion_dmh.py pilar`) y los últimos 15 días en cada corrida, en `salida/arriba_observada.csv` (columna `L`) | Dirección de Meteorología e Hidrología del Paraguay | meteorologia.gov.py |
| Pronóstico experimental de Asunción (se archiva; no entra en el modelo, solo la altura observada que trae cada informe, igual a la de la DMH) | B. A. Pereira Zelaya y A. Wehrle Martínez (PEISA), modelo GR4J | bpereirapy.github.io |

Ceros de escala: Pilcomayo 52,29 m IGN (tabla INA), Corrientes 42,39 m IGN (base INA),
Formosa 47,30 m IGN provisional (a confirmar con el INA). El modelo no los necesita:
trabaja en la escala de cada puerto.

### Control de las lecturas

- Una lectura de los últimos tres días que se aparta más de 25 cm por día transcurrido de lo esperable (la última más el
  ritmo de los tres días anteriores; 35 cm en Pilcomayo y 75 en Corrientes) no se usa, y la página la muestra aparte
  con un aviso (`modelo.lectura_dudosa`). Con Formosa arriba de 7 m hay 1433 días medidos y habría descartado uno solo, el
  15/4/1998. Un error de carga de 20 cm o menos no se detecta: el río se mueve casi eso en un día.
- Si Formosa no tiene lectura de hoy, el pronóstico parte del último día que la tiene y la página lo dice. Si falta la de
  Pilcomayo o la de Corrientes, se repite la última, de hasta 3 días.
- Los carteles de récord y de tope de la defensa salen solo de una lectura de Prefectura, nunca del valor diario del INA
  (`familia.estado_hoy`).
- Si el INA no responde, las alturas anteriores salen de `salida/alturas_ina.csv` (copia que se actualiza en cada corrida) y
  su pronóstico, del último archivado (hasta 3 días; 7 el de Corrientes, que es semanal). Sin uno reciente, sigue el modelo propio.
- Cada problema queda en `avisos` de `salida/pronostico.json` y se imprime al final de la corrida como `AVISO:`.

El valor diario del INA para Formosa se parece a lo que Prefectura mide a la tarde: del 18 al 26/12/2026 coincidió con la
lectura de entre las 15 y las 20 h. Mientras el río sube, la de la mañana da unos 10 cm menos que el pronóstico de ese día.

## Modelo

1. **Equilibrio:** en días estables, `F ≈ −0,13 + 0,97·P + 0,29·C` (2681 días de 1988–2026, ±33 cm).
   El desfase `F_eq − F` mide cuánto le falta subir o bajar a Formosa.
2. **Tendencias** de 1, 3 y 7 días en las tres escalas y aceleración de Pilcomayo.
   **Asunción** (pocos km aguas arriba de Pilcomayo): altura, variación de 1, 3 y 7 días y desfase
   de Pilcomayo con su equilibrio con Asunción (`P ≈ 0,46 + 0,99·A` en días estables). Si en la
   corrida todavía no está la lectura de hoy, se usa la de ayer (el modelo se entrena con la serie
   desplazada un día) y, si tampoco está, el modelo sin Asunción; lo que se usó queda en `asuncion`
   de `salida/pronostico.json`.
   **Concepción** (~4 días aguas arriba de Asunción, ~7 de Formosa): subida de 3 y 7 días
   (`modelo.COLS_CONCEPCION`). Si falta la lectura de hoy, la de ayer; si tampoco, sin Concepción
   (`concepcion` en `salida/pronostico.json`).
   **Pilar** (aguas abajo de Formosa): nivel, subida de 3 y 7 días y desfase de Formosa con su
   equilibrio entre Pilcomayo y Pilar (`modelo.COLS_PILAR`). Misma regla si falta la lectura
   (`pilar` en `salida/pronostico.json`).
3. **Lluvias** acumuladas 3–30 días en cuatro zonas y lluvia pronosticada a 3 y 7 días.
4. Un modelo por horizonte (cambio `F(t+k) − F(t)`), promedio de Ridge y gradient boosting,
   con más peso en aguas altas. Se entrena con 1988–2026: los años 1988–2005 salen de
   `historia/historia_1988_2005.csv` (`modelo.USAR_HISTORIA`; ver la tabla de datos).
5. **Rango probable** (`pronostico.bandas_similares`): cuantiles 5 a 95 % de los errores de
   validación de los 60 casos del pasado más parecidos a hoy (desfase y subida de 3 días,
   estandarizados), ensanchados `1 + (d − d0)` veces cuando hoy está más lejos de esos casos (`d`)
   que lo típico en aguas altas (`d0`), con tope 2 (el 99 % de los casos de aguas altas del pasado
   quedó por debajo; el máximo, 2,3, fue en diciembre de 2015). La banda 10–90 cubre además a las
   tres fuentes (propio, propio con P y C del INA, INA). Los errores salen solo de los años de
   prueba 2006–2025 (`pronostico.AÑOS_VALIDACION`): sumando los de 1988–2005 la banda salía más
   angosta, pero en los días con desfase > 1 m de 2015-16 y 2023 el río quedó por encima del p90
   a 14 días el 18 % de las veces (con solo 2006–2025, el 2 %). Probado dejando afuera cada año:
   con desfase > 1 m la banda 10–90 cubrió 77–91 % de los casos según el plazo, contra 41–52 % de
   la banda anterior (cuantiles fijos de todas las crecidas). Los cuantiles de cada día quedan en `cuantiles` de `salida/pronostico.json`.
   Cobertura de la banda 10–90 (nominal 80 %), dejando afuera cada año de 2006–2025, con Asunción,
   Concepción y Pilar: 78–79 % en todos los plazos; con Formosa por encima de 6,5 m, 88 % a 1 día y
   93 % a 14. En la crecida de diciembre de 2026 (modelo entrenado hasta 2025, sin lluvia futura,
   días del 1 al 21/12) el río quedó por encima del rango en 60 de 90 casos a 8–12 días (contado el 28/12). Es la
   banda del modelo propio, sin la combinación con el INA. Estos números están escritos a mano en
   el pie de `plantilla_familia.html`: actualizarlos si cambia el modelo.
6. **Pico como rango** (`pico` en el JSON): fechas en que el central queda a menos de 10 cm de su
   máximo y alturas entre el mayor p10 y el mayor p90; `abierto` indica que esa meseta llega al
   último día (el máximo podría ser más tarde).

Validación cruzada por años (2006–2025; cada año se pronostica con un modelo entrenado con todos
los demás desde 1988), RMSE en aguas altas:

| Horizonte | Modelo | Persistencia |
|---|---|---|
| 1 día | 2 cm | 5 cm |
| 3 días | 4 cm | 15 cm |
| 7 días | 9 cm | 34 cm |
| 14 días | 18 cm | 64 cm |

Asunción observada (`experimento_asuncion.py`, mismos casos con y sin ella): RMSE general a 7 días
20,6 → 19,2 cm y a 14 días 38,7 → 36,9 cm; con Formosa > 7,8 m, 10,6 → 9,5 cm a 7 días y
20,2 → 18,5 cm a 14 días. Mejora en 18 de los 20 años a 7 y 14 días; con la lectura de ayer
queda más o menos la mitad de la mejora (10,1 cm a 7 días con Formosa > 7,8 m).

Concepción (`experimento_concepcion.py`, mismos casos con y sin ella, significancia con el año
como unidad): RMSE general 9,3 → 9,2 cm a 3 días, 19,2 → 18,8 a 7 y 37,0 → 35,8 a 14; mejora en 16,
15 y 18 de 20 años (t y Wilcoxon p ≤ 0,002). Con Formosa > 6,5 m (7 años) no hay diferencia
significativa: 9,3 → 9,4 cm a 7 días y 19,0 → 18,2 a 14. Sumar el nivel de Concepción, su
diferencia con Asunción o Vallemí empeoraba en aguas altas.

Pilar (`experimento_pilar.py`, mismos casos con y sin ella, sobre el modelo con Concepción): RMSE
general 9,2 → 8,7 cm a 3 días, 18,8 → 18,2 a 7 y 35,8 → 35,8 a 14. Con Formosa > 6,5 m (7 años):
4,6 → 4,1 cm a 3 días y 9,4 → 8,7 a 7, mejor en los 7 años (t p = 0,001; Wilcoxon p = 0,016); a 14 días,
18,2 → 17,9, sin diferencia significativa.

Corrección del 22/12/2026 (`modelo.variables`): las lluvias futuras de 3 y 7 días se entrenaban con
los días 3 a 5 y 7 a 13, pero en cada corrida se cargaban los días 1 a 3 y 1 a 7. Ahora las dos usan
los mismos días. La validación de arriba ya está rehecha; las comparaciones de Asunción, Concepción y Pilar son
anteriores a la corrección. RMSE general antes y después: 18,2 → 16,6 cm a 7 días y 35,8 → 32,6 a 14;
con Formosa > 6,5 m, 8,8 → 8,5 y 18,4 → 17,7.

En crecidas rápidas (Pilcomayo > 6 m subiendo > 30 cm en 3 días, 18 casos) subestima
~10 cm a 7 días y ~32 cm a 14 días.

## Pronóstico del INA y combinación

- `datos.py` archiva cada día la última corrida del INA para Formosa, Pilcomayo y Corrientes en
  `salida/ina_archivo/` (el INA solo publica la última).
- `modelo.py` (`entrenar_fut`): versión del modelo que además recibe Pilcomayo y Corrientes en t+k.
  Se entrena con lo observado; en operación usa el pronóstico del INA ajustado a la lectura de hoy.
  Validación: con trayectoria exacta, el error a 7 días en crecidas rápidas baja de 17 a 10 cm;
  con ±5 cm/día de error en esa trayectoria ya no mejora.
- `combinar.py`: combina propio (F+k), propio con trayectoria INA (D+k) e INA directo (I+k) con
  pesos ∝ 1/ECM verificado por horizonte, con un prior de 10 casos que arranca en partes iguales.
  Cuentan solo los errores del modelo vigente: las corridas del 17 al 21/12/2026, de versiones anteriores, se
  reemplazan por las mismas fechas rehechas con el código actual (`salida/historial_rehecho.csv`). El historial y la
  tabla de aciertos de la página siguen con lo que se publicó.
  Más allá del horizonte del INA se mantiene la diferencia combinado − propio del último día.
  `salida/historial.csv` guarda las cuatro series (X+k = combinado).

## Archivo de rangos y probabilidades

`rangos.py` agrega en cada corrida 14 filas (una por horizonte) a `salida/rangos_archivo.csv`: los
cuantiles 5 a 95 % del día, la probabilidad diaria de superar cada altura (alerta, evacuación, 1983 y
defensa), los valores centrales, la versión del modelo (`modelo.VERSION`, a mano, y una huella del
código) y si usó Asunción, Concepción y Pilar. Las columnas están explicadas al principio de `rangos.py`.
Las corridas del 18 al 21/12/2026 se recuperaron de los `pronostico.json` guardados en git; las
anteriores a la tarde del 19/12 solo tienen p10 y p90, sin probabilidades.

`python3 rangos.py` compara lo archivado con lo que pasó: qué parte de las alturas cayó dentro del
rango 10–90 y, para cada altura y plazo (3, 7 y 14 días), la probabilidad anunciada contra las veces
que se superó. Los días seguidos se parecen mucho entre sí, así que una sola crecida no alcanza para
juzgar los porcentajes.

Herramienta de seguimiento personal, no aviso oficial.

## Página para compartir (`publico/`)

`familia.py` genera una versión simple, pensada para el celular: etiqueta de estado con su explicación (por debajo de alerta, nivel de alerta, supera evacuación, crecida sin precedentes, al tope de la defensa), regla vertical con el nivel entre evacuación, 1983 y la defensa (solo en los dos niveles más altos), bloque de emergencias (también solo en esos dos niveles) con teléfonos, indicación oficial y declaración vigentes (teléfonos y declaración se cargan a mano en `TELEFONOS` y `DECLARACION`; la indicación está en `indicacion.json`, se revisa todas las noches y se oculta a los 3 días sin revisarla), tres números (mañana, en 7 días y el del INA) y el botón al mapa, siempre pegados a la altura de hoy, probabilidad de superar la crecida de 1983, gráfico táctil con las líneas de la crecida de 1983 y la defensa de la ciudad (y las de alerta y evacuación, solo con el río por debajo de 8,30 m), referencias con su probabilidad de superarlas y lista día por día. También genera `tarjeta.png`, la vista previa que muestra WhatsApp al pegar el link. Se publica en un repo público aparte con GitHub Pages; la dirección se configura en `URL_PUBLICA`.

### Referencias (`referencias.json`)

Alturas para ubicarse, en la escala del puerto: crecida de 1983 (10,73 m) y
defensa de la ciudad (11,70 m: el Gobierno de Formosa la da en 11,70 m por las obras de 2015 y notas
de 2026 hablan de "cota 12"; va la cifra oficial más baja, por prudencia).
**No entran en el modelo ni en el pronóstico**: solo se muestran. Para cada una la página da la
probabilidad aproximada de superarla en 3, 7 y 14 días (la mayor de las probabilidades diarias,
interpoladas entre los cuantiles). `familia.generar` deja el cálculo en `publico/referencias.json`.

**Cateura** (`cateura.py`): aviso sobre los lixiviados del vertedero de Asunción. Queda oculto salvo que la altura observada en Asunción llegue a 9,90 m (base de las piletas) o que se cargue un derrame confirmado en `DERRAME_CONFIRMADO`. Informa cuándo llegaría el agua a Formosa, qué traería y cuánto; los supuestos están en ese archivo. Además, `cateura.previo` marca cuando Asunción llega a 9,50 m (40 cm antes): va en `cateura_previo` de `publico/referencias.json`, solo para la notificación, y no se muestra en la página.

Criterio: solo van alturas con fuente confiable y sin mucha dispersión entre fuentes; un dato dudoso
se saca en vez de mostrarlo con advertencias. Por eso se sacaron (dic 2026):

- Crecida de 2016 (9,81 m): se sacó para dejar en el gráfico solo alerta, evacuación, 1983 y defensa.

- Desagües: el cierre de compuertas es gradual: las primeras estaciones cerraron antes de los 6 m y
  con 7,27 m ya eran diez barrios.
- Agua potable: no hay una altura publicada de contaminación (Aguas de Formosa solo dijo que evaluó
  hasta 8,50–9 m).
- Aeropuerto: sin dato oficial; solo una estimación por su elevación (± 0,5 m).
- Ruta 11 a Resistencia: estimación satelital de otro análisis (± 1,5 m), que además depende del
  Paraná en Barranqueras y no de Formosa.

## Lluvia de los últimos días (INA)

NASA POWER publica con 2 a 4 días de atraso. `datos.lluvia_ina_reciente()` baja la lluvia observada por cuenca del INA (pluviómetros, `campo`, y CPC; solo ~3 meses de historia, con 1–2 días de atraso) y `modelo._relleno_ina()` completa con ella los días que faltan en los grupos local, cercano y medio. Para cada grupo y fuente elige el desfase de fecha (−1/0/+1 día) que mejor correlaciona con NASA POWER y lleva los valores a su escala con el cociente de sumas en los meses comunes. El Pantanal no tiene cuenca equivalente en el INA y sus días faltantes siguen en 0. El detalle queda en `lluvia_completada_ina` de `salida/pronostico.json`.

## Archivo del pronóstico de Asunción

En cada corrida `datos.asuncion()` guarda en `salida/asuncion_archivo/AAAA-MM-DD.json` las emisiones
nuevas del [pronóstico experimental del río Paraguay en Asunción](https://bpereirapy.github.io/riopy-asuncion/)
(modelo GR4J con lluvia CHIRPS-GEFS, 60 días, percentiles 5 a 95, caudal en Asunción y aportes de
Porto Murtinho y afluentes), leídas del gráfico de cada informe porque la página no tiene descarga.
Todavía **no entra en el pronóstico**: se archiva para medir su acierto. Pilcomayo repite a Asunción
con un día de atraso (`P(t) ≈ A(t−1) + 0,69 m`, desvío 4,5 cm en oct–dic 2026), así que su pronóstico
puede usarse como trayectoria de Pilcomayo, como hoy la del INA. En una prueba con las emisiones del
13 al 19/12/2026 mejoró el pronóstico de Formosa a 2–6 días, pero en una simulación 2006–2025 con
su error publicado no mejoró en general; por eso la idea es sumarlo a `combinar.py` como otra fuente,
pesada por su acierto verificado, cuando haya unas semanas de archivo.

## Archivo del pronóstico de lluvia

En cada corrida `datos.archivar_lluvia_pronostico()` guarda en `salida/lluvia_pronostico_archivo/` el GFS por cuenca del INA y el GFS y el ECMWF actualizados de Open-Meteo (el promedio de estos dos es el que usa el modelo) en los 7 puntos de lluvia, a 16 días, y `datos.lluvia_smn_wrf()` guarda el WRF del SMN (`*_smn_wrf.json`, promedio en un cuadrado de ~28 km alrededor de cada punto). Con 2–3 meses de archivo se puede medir el error de cada pronóstico por cuenca y plazo, y calibrar cuánto peso darle a la lluvia futura (el modelo hoy la trata como si fuera exacta, porque se entrenó con la lluvia observada). Ojo: la serie GFS del INA guarda para cada fecha el valor emitido 5 días antes y no lo actualiza.


## Licencia

Código bajo licencia MIT (ver `LICENSE`), sin garantía de ningún tipo. Los datos son de sus fuentes y
siguen sus propias condiciones: alturas de Prefectura Naval Argentina e INA; lluvia de NASA POWER
(NASA Langley Research Center), Open-Meteo (CC BY 4.0, datos de NOAA GFS y ECMWF), SMN (WRF, datos
abiertos) e INA; historia 1988–2005 de la Dirección de Meteorología e Hidrología del Paraguay. Si usás
los datos, citá esas fuentes.
