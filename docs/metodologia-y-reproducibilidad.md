# Metodología, arquitectura y reproducibilidad

Este documento concentra los detalles técnicos de generación de datos, diseño de las redes CNN 1D, integración con GNU Radio y pasos exactos para reproducir el entrenamiento, la exportación y las figuras del repositorio.

---

## 1. Generación de señales y particiones

El conjunto principal ([`modelos/datos/dataset_senales.csv`](../modelos/datos/dataset_senales.csv)) contiene **600 ventanas** con ruido: 300 senoidales (clase `1`), 150 cuadradas y 150 triangulares (clase `0`). Todos los rangos y parámetros se definen en [`configuracion.yml`](../configuracion.yml).

Para $n = 0, \dots, 1023$ con frecuencia de muestreo $f_s = 8000\text{ Hz}$:

- **Frecuencia $f$:** muestreada uniformemente en $[100,\ 1000]\text{ Hz}$.
- **Amplitud $A$:** muestreada uniformemente en $[0.25,\ 1.0]$.
- **Fase inicial $\phi$:** muestreada uniformemente en $[0^\circ,\ 360^\circ]$.
- **Senoidal:** $x[n] = A\sin(2\pi f n / f_s + \phi)$ con $\phi$ en radianes.
- **Cuadrada:** toma $+A$ o $-A$ según el signo de la senoidal base.
- **Triangular:** $(2A / \pi)\arcsin(x[n] / A)$.
- **Ruido aditivo:** ruido gaussiano de media cero y desviación estándar $r \max_n |x[n]|$, con $r \sim \mathcal{U}(0.05,\ 0.20)$ por ventana en el CSV principal ([`modelos/ruido.py`](../modelos/ruido.py)).

Las redes reciben únicamente las 1024 muestras crudas en `float32`, conservando su escala de amplitud original.

### Particiones y pesos entrenados

Con semilla fija `42`, la división sigue una proporción **70 % entrenamiento / 15 % validación / 15 % prueba**:

- El detector de referencia estratifica por clase binaria ([`modelos/clasificador_cnn/division_datos.py`](../modelos/clasificador_cnn/division_datos.py)).
- El estimador filtra únicamente las señales senoidales y aplica una permutación propia ([`modelos/estimador_cnn/preparar_estimador.py`](../modelos/estimador_cnn/preparar_estimador.py)).
- El experimento de ruido construye un conjunto limpio temporal y duplica las particiones de entrenamiento y validación agregando una copia ruidosa por ventana para el detector aumentado ([`modelos/clasificador_cnn/prueba_clasificador_ruido/experimento_ruido.py`](../modelos/clasificador_cnn/prueba_clasificador_ruido/experimento_ruido.py)).

| Modelo | Entrenamiento | Validación | Prueba | Época guardada | Pérdida val. | Exactitud val. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| [Detector de referencia](../modelos/clasificador_cnn/modelos/detector_senoidal_cnn.pt) | 420 | 90 | 90 | 15 | 0.26764 | 88.89 % |
| Detector limpio (experimento de ruido) | 420 | 90 | 90 por nivel | — | — | — |
| [Detector aumentado](../modelos/clasificador_cnn/prueba_clasificador_ruido/modelos/detector_senoidal_cnn_ruido.pt) | 840 | 180 | 90 por nivel | 15 | 0.18453 | 90.00 % |
| [Estimador de parámetros](../modelos/estimador_cnn/modelos/estimador_parametros_cnn.pt) | 210 | 45 | 45 | 7 | 0.27188 | No aplica |

> Los valores de validación proceden de los tres checkpoints conservados. En el detector limpio del experimento, el archivo de pesos es temporal y el barrido queda registrado en CSV.

En el experimento de ruido, las 840 ventanas de entrenamiento del detector aumentado proceden de **420 señales distintas**, cada una con su copia ruidosa. Con lotes de hasta 32 ventanas y una actualización de Adam por lote, el detector limpio realiza **14 actualizaciones por época** y el aumentado, **27**. Se conservan los lotes finales de 4 y 8 ventanas, respectivamente. En prueba, ambos detectores reciben las mismas 90 señales de origen y, para cada intensidad, exactamente las mismas muestras de ruido.

### Procedencia de modelos y grafos exportados

```mermaid
flowchart TD
    G["Generador de señales + configuracion.yml"] --> D["CSV principal con ruido"]
    G --> L["Conjunto limpio temporal"]
    D --> B["Detector de referencia"]
    D -->|Solo senoidales| E["Estimador de parámetros"]
    L --> C["Detector limpio"]
    L -->|Originales + copias con ruido| A["Detector aumentado"]
    C --> R["Barrido de ruido"]
    A --> R
    A --> OD["Detector ONNX (con sigmoide)"]
    E --> OE["Estimador ONNX"]
```

---

## 2. Arquitectura de las redes y entrenamiento

Ambas redes se entrenan por separado en CPU durante 20 épocas con **Adam** (`lr = 0.001`). Cada lote contiene hasta 32 ventanas de 1024 muestras. Al finalizar se recuperan los pesos de la época con menor pérdida de validación.

- **Detector** ([`modelos/clasificador_cnn/modelo_cnn.py`](../modelos/clasificador_cnn/modelo_cnn.py)): minimiza `BCEWithLogitsLoss` sobre un *logit* por ventana.
- **Estimador** ([`modelos/estimador_cnn/modelo_estimador.py`](../modelos/estimador_cnn/modelo_estimador.py)): minimiza `MSELoss` sobre cuatro salidas internas.

### Extractor convolucional compartido en estructura (pesos independientes)

Las dos redes reciben datos con la forma `(B, 1, 1024)`. La primera dimensión, `B`, cuenta las ventanas agrupadas en un lote. Cada ventana tiene un canal y 1024 muestras. Cada capa convolucional `Conv1d` va seguida de `BatchNorm1d` y `ReLU`.

| Bloque | Canales | Núcleo / relleno | Reducción temporal | Salida por ventana |
| :---: | :---: | :---: | :--- | :---: |
| 1 | 1 → 16 | 9 / 4 | MaxPool1d (factor 2) | 16 × 512 |
| 2 | 16 → 32 | 7 / 3 | MaxPool1d (factor 2) | 32 × 256 |
| 3 | 32 → 64 | 5 / 2 | Sin reducción | 64 × 256 |

### Cabezas de salida y decodificación

- **Detector (14 369 parámetros):** promedia globalmente los 64 canales a lo largo del eje temporal y aplica una capa lineal `64 → 1`.
- **Estimador (80 484 parámetros):** aplica promedio adaptativo conservando 8 posiciones por canal (`64 × 8 = 512`), proyecta a `128` con capa lineal + `ReLU`, y conecta tres cabezas lineales para frecuencia normalizada, amplitud normalizada y el par $(\sin\phi, \cos\phi)$.

Para el entrenamiento, la frecuencia y la amplitud se escalan al intervalo $[0, 1]$ mediante los límites de [`configuracion.yml`](../configuracion.yml). Al decodificar la salida, el bloque recorta ambas predicciones a ese intervalo y recupera la frecuencia en Hz y la amplitud en la escala de la señal.

El estimador también predice el seno y el coseno de la fase. El bloque recupera el ángulo con `atan2(seno_estimado, coseno_estimado)`, convierte el resultado de radianes a grados y aplica módulo 360 para expresarlo entre 0° y 360° (sin incluir 360°). El error de fase se mide por la distancia más corta entre los dos ángulos. Por ejemplo, entre una fase real de 359° y una estimada de 1° hay 2° de error.

$$e_\phi = \left|\left((\hat{\phi} - \phi + 180) \bmod 360\right) - 180\right|$$

### Exportación a ONNX

El script [`onnx/exportacion_onnx.py`](../onnx/exportacion_onnx.py) exporta ambos modelos con `torch.onnx.export(..., dynamo=True)`, **opset 18**, pesos embebidos y dimensión de lote dinámica `B`. En el detector se incorpora la activación sigmoide dentro del grafo para entregar directamente la probabilidad en $[0, 1]$.

| Modelo | Entrada (`float32`) | Salida (`float32`) | Valores por ventana |
| :--- | :--- | :--- | :--- |
| Detector | `muestras (B, 1, 1024)` | `probabilidad_senoidal (B, 1)` | Probabilidad senoidal. |
| Estimador | `muestras (B, 1, 1024)` | `parametros_internos (B, 4)` | Frecuencia normalizada, amplitud normalizada, seno de la fase y coseno de la fase, en ese orden. |

---

## 3. Detalles de integración con GNU Radio

El diagrama [`gnu_radio/clasificacion_senales_senoidales_cnn_onnx.grc`](../gnu_radio/clasificacion_senales_senoidales_cnn_onnx.grc) arranca con una senoidal de 440 Hz, amplitud 0.75 y fase inicial de 45°. La fuente gaussiana usa semilla `42` y amplitud `ruido_relativo * amplitud` (inicialmente `0`).

Los **45°** corresponden al arranque de la fuente. El estimador toma como referencia la primera muestra de **cada ventana**. A 440 Hz y 8 kHz de muestreo, las 1024 muestras abarcan $440 \times 1024 / 8000 = 56.32$ ciclos. La parte fraccionaria equivale a $0.32 \times 360^\circ = 115.2^\circ$. Si la frecuencia se mantiene, las fases teóricas al comienzo de las tres primeras ventanas son **45°, 160.2° y 275.4°**. Esta es la referencia para interpretar la lectura del puerto de fase.

```mermaid
flowchart TD
    F["Signal Source"] --> SUM["Add"]
    N["Noise Source"] --> SUM
    SUM --> T["Throttle (8 kHz)"]
    T --> TIME["QT GUI Time Sink"]
    T --> V["Stream to Vector (1024)"]
    V --> B["Bloque ONNX"]
    B -->|5 puertos| OUT["QT GUI Number Sink"]
```

- `Stream to Vector` forma ventanas consecutivas sin solapamiento. A 8 kHz, cada ventana abarca 128 ms de señal. La latencia del flujo desde la entrada hasta la entrega de resultados sigue pendiente de medición.
- [`gnu_radio/bloque_inferencia_onnx.py`](../gnu_radio/bloque_inferencia_onnx.py) entrega un escalar `float32` por puerto y por ventana:
  - **Puerto 0.** Probabilidad senoidal en `[0, 1]` para cualquier decisión. La vista Qt la multiplica por 100.
  - **Puerto 1.** Decisión binaria. Un `1` indica que se ejecutó el estimador. Un `0` indica que la ventana fue rechazada y los puertos 2, 3 y 4 se rellenaron con ceros.
  - **Puerto 2.** Frecuencia estimada en Hz.
  - **Puerto 3.** Amplitud estimada.
  - **Puerto 4.** Fase estimada en grados al comienzo de la ventana.

### Notas de configuración y ejecución en copia aislada

- Companion fija `samp_rate=8000` y `numero_muestras=1024` de forma independiente a [`configuracion.yml`](../configuracion.yml).
- En entrenamiento y validación, el detector calcula la exactitud con `logit >= 0` (equivalente al umbral `0.5`). Evaluación e inferencia leen el umbral del archivo YAML.
- Al ejecutar el flujo generado, el bloque embebido carga el código desde la copia del proyecto que contiene ese flujo. Al abrir el diagrama o compilarlo con `grcc`, Companion también evalúa el bloque en memoria. Desde la raíz de la copia que se desea usar, prepara **radioconda Prompt** y abre el diagrama en esa misma sesión.

```bat
set "PYTHONPATH=%CD%;%PYTHONPATH%"
gnuradio-companion gnu_radio/clasificacion_senales_senoidales_cnn_onnx.grc
```

En la revisión histórica `eaf32df` y en el tag `1`, el bloque embebido aún contiene la ruta absoluta de desarrollo. Para ejecutar una de esas revisiones cuando también exista la carpeta original en el equipo, precarga el bloque desde la raíz de la copia histórica.

```bat
python -c "import runpy, sys; from gnu_radio import bloque_inferencia_onnx; sys.path.insert(0, 'gnu_radio'); runpy.run_module('clasificacion_senales_senoidales_cnn_onnx', run_name='__main__')"
```

---

## 4. Reproducibilidad completa

### Revisión de referencia

El commit **`eaf32df970a8e2ade15f83dbeb3f3c44e80fb444`** de `main` conserva el código, la configuración, el CSV principal, los pesos de PyTorch, los grafos ONNX y las figuras de evaluación que sirven de base a estos resultados. Esta guía y la captura de GNU Radio del README se elaboraron después. Los siguientes comandos de PowerShell extraen la revisión experimental en una carpeta independiente.

```powershell
$revision = 'eaf32df970a8e2ade15f83dbeb3f3c44e80fb444'
git archive --format=zip --output=../senoidales-eaf32df.zip $revision
Expand-Archive -LiteralPath ../senoidales-eaf32df.zip -DestinationPath ../senoidales-eaf32df
Set-Location ../senoidales-eaf32df
```

### Entorno completo de verificación (Windows, Python 3.11.17)

[`requirements.txt`](../requirements.txt) declara las siete dependencias directas sin fijar versiones. Para replicar el entorno comprobado (PyTorch `2.15.0+cpu`), sobre el entorno virtual de inferencia instala los cuatro paquetes adicionales:

```powershell
python -m pip install numpy==2.4.6 PyYAML==6.0.3 onnxruntime==1.32.0
python -m pip install matplotlib==3.11.2 torch==2.15.0 onnx==1.23.2 onnxscript==0.7.2
```

### Reproducción de evaluaciones y figuras (usando pesos guardados)

> Los scripts de visualización escriben sus archivos PNG en rutas fijas; ejecútalos sobre una copia separada si deseas preservar intactas las figuras del repositorio.

```powershell
python -m modelos.integracion_modelos
python -m modelos.estimador_cnn.evaluacion_modelo
python -m representaciones_visuales.resultados_modelo_clasificador --sin-mostrar
python -m modelos.estimador_cnn.vizualizar_estimador
python -m representaciones_visuales.visualizar_dataset senal_000001
```

### Comprobaciones con los modelos guardados

Los ejemplos se ejecutan desde la raíz del repositorio. Los de clasificación y estimación utilizan el entorno completo de PyTorch. Las pruebas de integración utilizan el entorno indicado en cada ejemplo.

<details>
<summary>Reproducir los aciertos y errores del detector desplegado por nivel de ruido</summary>

El experimento aplica cinco intensidades a las mismas 90 ventanas. Este ejemplo usa el detector aumentado guardado, la semilla del proyecto y una copia temporal del conjunto limpio.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from modelos.clasificador_cnn.prueba_clasificador_ruido import experimento_ruido as experimento

detector, _ = experimento.cargar_modelo_entrenado(experimento.RUTA_MODELO_RUIDO)
with TemporaryDirectory() as carpeta:
    ruta = Path(carpeta) / "senales_limpias.csv"
    experimento.crear_dataset(ruta_salida=ruta, ruido_activado=False)
    prueba = experimento.preparar_datos(ruta_dataset=ruta)["prueba"]
    resultados = experimento.evaluar_niveles_de_ruido(detector, prueba)

print("Ruido | Senoidales detectadas | Senoidales omitidas | Falsas alarmas")
for fila in resultados:
    print(fila["intensidad_ruido"], fila["verdaderos_positivos"],
          fila["falsos_negativos"], fila["falsos_positivos"], sep=" | ")
```

</details>

<details>
<summary>Calcular los errores del estimador en las 45 senoidales de prueba</summary>

Las tres columnas corresponden a frecuencia, amplitud y fase, en ese orden. Para la tercera se calcula la distancia angular mínima.

```python
import numpy as np
from modelos.estimador_cnn.evaluacion_modelo import diferencia_fase_grados, evaluar_estimador_guardado

resultado, _, _ = evaluar_estimador_guardado()
estimado = resultado["predicciones"]
real = resultado["parametros_reales"]
errores = np.abs(estimado - real)
errores[:, 2] = diferencia_fase_grados(estimado[:, 2], real[:, 2])
print("Media", errores.mean(axis=0))
print("Mediana", np.median(errores, axis=0))
print("Ventanas con error de fase superior a 90°", np.count_nonzero(errores[:, 2] > 90))
```

</details>

<details>
<summary>Comprobar la exportación de PyTorch a ONNX</summary>

En el entorno completo, esta comparación comprueba cada grafo y calcula la mayor diferencia absoluta entre las salidas de PyTorch y ONNX Runtime en CPU. Se prueban una senoidal de 100 Hz y amplitud 1.0, una senoidal de 1000 Hz y amplitud 0.25 y una cuadrada de 100 Hz. La primera ventana se evalúa por separado y luego se evalúan las tres juntas. Las tolerancias absoluta y relativa son de `1e-5`.

```python
import sys
sys.path.insert(0, "onnx")

from exportacion_onnx import comparar_pytorch_onnx, RUTA_DETECTOR_ONNX, RUTA_ESTIMADOR_ONNX
from modelos.integracion_modelos import cargar_sistema

detector, estimador = cargar_sistema()
print(comparar_pytorch_onnx(detector, RUTA_DETECTOR_ONNX, incluir_sigmoid=True))
print(comparar_pytorch_onnx(estimador, RUTA_ESTIMADOR_ONNX))
```

</details>

<details>
<summary>Procesar una senoidal y una cuadrada con la API de Python</summary>

Usar el entorno de inferencia ONNX del [inicio rápido](../README.md#inicio-rápido).

```python
import sys
sys.path.insert(0, "onnx")

from inferencia_onnx import analizar_senal_onnx, cargar_sistema_onnx
from modelos.generador_senales import generar_cuadrada, generar_senoidal

detector, estimador = cargar_sistema_onnx()
for generar in (generar_senoidal, generar_cuadrada):
    _, muestras = generar(550, 0.625, 180)
    print(generar.__name__, analizar_senal_onnx(muestras, detector, estimador))
```

</details>

<details>
<summary>Leer los cinco puertos del bloque de GNU Radio</summary>

Usar el Python de **Radioconda**. El flujo procesa primero la senoidal y luego la cuadrada. Cada fila impresa contiene la probabilidad senoidal, la decisión, la frecuencia, la amplitud y la fase de una ventana.

```python
import numpy as np
from gnuradio import blocks, gr

from gnu_radio.bloque_inferencia_onnx import BloqueInferenciaONNX
from modelos.generador_senales import NUMERO_MUESTRAS, generar_cuadrada, generar_senoidal

_, senoidal = generar_senoidal(550, 0.625, 180)
_, cuadrada = generar_cuadrada(550, 0.625, 180)
entrada = np.concatenate((senoidal, cuadrada)).astype(np.float32)

flujo = gr.top_block()
fuente = blocks.vector_source_f(entrada.tolist(), False)
ventanas = blocks.stream_to_vector(gr.sizeof_float, NUMERO_MUESTRAS)
inferencia = BloqueInferenciaONNX()
flujo.connect(fuente, ventanas, inferencia)

salidas = [blocks.vector_sink_f() for _ in range(5)]
for puerto, salida in enumerate(salidas):
    flujo.connect((inferencia, puerto), salida)

flujo.run()
for p, decision, frecuencia, amplitud, fase in zip(*(salida.data() for salida in salidas)):
    print(f"{p:.2%}  {decision:.0f}  {frecuencia:.2f} Hz  {amplitud:.3f}  {fase:.2f}°")
```

</details>

### Reentrenamiento completo y exportación

```powershell
python -m modelos.dataset
python -m modelos.clasificador_cnn.entrenar_modelo
python -m modelos.estimador_cnn.entrenar_estimador
python -m modelos.clasificador_cnn.prueba_clasificador_ruido.experimento_ruido
python onnx/exportacion_onnx.py
```

---

## 5. Referencias técnicas

- PyTorch: [Conv1d](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Conv1d.html) · [BCEWithLogitsLoss](https://docs.pytorch.org/docs/2.15/generated/torch.nn.BCEWithLogitsLoss.html) · [MSELoss](https://docs.pytorch.org/docs/2.15/generated/torch.nn.MSELoss.html) · [Exportación ONNX](https://docs.pytorch.org/docs/2.15/onnx.html)
- ONNX y ONNX Runtime: [ONNX Checker](https://onnx.ai/onnx/api/checker.html) · [Python API Summary](https://onnxruntime.ai/docs/api/python/api_summary.html)
- GNU Radio: [Stream to Vector](https://www.gnuradio.org/doc/doxygen/classgr_1_1blocks_1_1stream__to__vector.html) · [Signal Source (`sig_source_impl.cc` v3.10.12.0)](https://github.com/gnuradio/gnuradio/blob/v3.10.12.0/gr-analog/lib/sig_source_impl.cc) · [Radioconda Installer](https://github.com/radioconda/radioconda-installer)
