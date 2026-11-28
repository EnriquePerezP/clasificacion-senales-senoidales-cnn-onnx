<div align="center">

# Clasificación de señales senoidales con CNN y ONNX Runtime

**Detección de senoidales y estimación de frecuencia, amplitud y fase en GNU Radio**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.15](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ONNX Runtime CPU](https://img.shields.io/badge/ONNX%20Runtime-CPU-005CED?style=flat&logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![GNU Radio 3.10](https://img.shields.io/badge/GNU%20Radio-3.10.12-FF6905?style=flat)](https://www.gnuradio.org/)

[Descripción](#descripción-general) · [Arquitectura](#arquitectura) · [Inicio rápido](#inicio-rápido) · [Resultados](#resultados) · [Estructura](#estructura-del-repositorio) · [Documentación técnica](docs/metodologia-y-reproducibilidad.md)

<br>

<img src="docs/figuras/inferencia-gnu-radio.png" alt="Simulación en GNU Radio con la señal de entrada y las cinco salidas del bloque ONNX" width="100%">

<sub>La fuente genera una senoidal de 440 Hz y amplitud 0.75, con el ruido desactivado. En la ventana mostrada, el detector asigna una probabilidad senoidal de 99.56 % y el estimador devuelve 444.23 Hz y una amplitud de 0.653.</sub>

</div>

---

## Descripción general

Como primera etapa de la residencia profesional sobre **radio definida por software (SDR) cognitiva con inteligencia artificial**, se validó en simulación la integración de dos redes convolucionales unidimensionales (CNN 1D) en un flujo de GNU Radio. La tarea consiste en reconocer señales senoidales entre tres formas de onda sintéticas y estimar sus parámetros.

El **detector** recibe una ventana de 1024 muestras reales. Si la probabilidad senoidal alcanza el umbral de 0.5, el **estimador** calcula la frecuencia, la amplitud y la fase al comienzo de esa ventana. Los modelos se entrenaron en PyTorch y se exportaron a ONNX. Tanto la API de Python como el bloque síncrono de GNU Radio ejecutan la inferencia en CPU con **ONNX Runtime**.

| Parámetro | Especificación |
| :--- | :--- |
| Ventana de entrada | 1024 muestras reales (`float32`), muestreo a 8 kHz (128 ms por ventana) |
| Clases evaluadas | Senoidal (clase positiva) frente a cuadrada y triangular (clase negativa) |
| Rangos de generación | Frecuencia: 100–1000 Hz · Amplitud: 0.25–1.0 · Fase: 0°–360° |
| Modelos desplegados | Detector CNN 1D (14 369 parámetros) + Estimador CNN 1D (80 484 parámetros) |
| Motor de inferencia | ONNX Runtime (`CPUExecutionProvider`, opset 18, lote dinámico `B`) |

---

## Arquitectura

Los cinco puertos del bloque de GNU Radio entregan, en orden, **la probabilidad senoidal, la decisión, la frecuencia, la amplitud y la fase** de cada ventana. El primer puerto conserva el valor `p` calculado por el detector en ambas ramas. Con decisión `0`, los ceros en los últimos tres puertos indican que se omitió la estimación.

```mermaid
flowchart TD
    S["Señal real a 8 kHz"] --> V["Stream to Vector (1024 muestras)"]
    V --> D["Detector CNN 1D"]
    D --> G{"p >= 0.5"}
    G -- "Sí" --> E["Estimador CNN 1D"]
    G -- "No" --> O1["Salida (p, 0, 0, 0, 0)"]
    E --> O2["Salida (p, 1, frecuencia, amplitud, fase)"]
```

### Contratos de los modelos ONNX

| Modelo | Archivo | Entrada `muestras` | Salida (`float32`) |
| :--- | :--- | :--- | :--- |
| Detector aumentado | [`detector_senoidal_cnn_ruido.onnx`](onnx/modelos/detector_senoidal_cnn_ruido.onnx) | `(B, 1, 1024)` | `probabilidad_senoidal (B, 1)` con sigmoide integrada |
| Estimador de parámetros | [`estimador_parametros_cnn.onnx`](onnx/modelos/estimador_parametros_cnn.onnx) | `(B, 1, 1024)` | `parametros_internos (B, 4)`: frecuencia norm., amplitud norm., $\sin\phi$, $\cos\phi$ |

El detalle de capas convolucionales, normalización de objetivos, generación del dataset y entrenamiento se encuentra en [`docs/metodologia-y-reproducibilidad.md`](docs/metodologia-y-reproducibilidad.md).

---

## Inicio rápido

### 1. Inferencia en Python (ONNX Runtime)

El entorno de inferencia se probó con **Python 3.11** en Windows. Desde una sesión de PowerShell donde `python --version` indique `3.11.x`, los siguientes comandos clonan el repositorio y ejecutan un ejemplo.

```powershell
git clone https://github.com/EnriquePerezP/clasificacion-senales-senoidales-cnn-onnx.git
cd clasificacion-senales-senoidales-cnn-onnx

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install numpy==2.4.6 PyYAML==6.0.3 onnxruntime==1.32.0

python onnx/inferencia_onnx.py
```

#### Uso programático mínimo

```python
import sys
sys.path.insert(0, "onnx")

from inferencia_onnx import analizar_senal_onnx, cargar_sistema_onnx
from modelos.generador_senales import generar_senoidal

detector, estimador = cargar_sistema_onnx()
_, muestras = generar_senoidal(frecuencia=550, amplitud=0.625, fase_grados=180)
resultado = analizar_senal_onnx(muestras, detector, estimador)
print(resultado)
```

### 2. Simulación interactiva en GNU Radio

Probado en Windows con **Radioconda** (GNU Radio 3.10.12.0, Python 3.12.9 y Qt 5.15.15). Desde **radioconda Prompt** (`cmd.exe`) en la raíz del proyecto:

```bat
python -m pip install numpy==2.2.3 PyYAML==6.0.2 onnxruntime==1.30.0
set "PYTHONPATH=%CD%;%PYTHONPATH%"
python gnu_radio/clasificacion_senales_senoidales_cnn_onnx.py
```

Para abrir y editar el diagrama de bloques en Companion:

```bat
gnuradio-companion gnu_radio/clasificacion_senales_senoidales_cnn_onnx.grc
```

La interfaz permite alternar entre onda senoidal, cuadrada y triangular, variar frecuencia, amplitud y nivel de ruido gaussiano, y observar la señal temporal junto con las cinco salidas del bloque (`probabilidad`, `decisión`, `frecuencia`, `amplitud` y `fase`).

---

## Resultados

### Detector de referencia

El detector entrenado con el conjunto principal de señales con ruido acertó **79 de 90 ventanas de prueba (87.78 %)**. Detectó 40 de las 45 senoidales. Las seis falsas alarmas correspondieron a señales triangulares. [Matriz de confusión y resultados por clase](docs/resultados-detallados.md#3-detector-de-referencia-sobre-el-csv-principal)

### Robustez del detector frente al ruido

Se compararon un detector entrenado con señales limpias y otro entrenado con esas mismas señales y una copia ruidosa de cada una. Este segundo detector se exportó a ONNX para GNU Radio. Ambos se evaluaron sobre las **mismas 90 ventanas de prueba** (45 senoidales y 45 no senoidales), con la misma realización de ruido para cada ventana y nivel. La intensidad $r$ es la razón entre la desviación estándar del ruido gaussiano añadido y el valor pico absoluto de la señal limpia. La tabla muestra la exactitud y su diferencia en puntos porcentuales (pp). [Resultados del barrido en CSV](modelos/clasificador_cnn/prueba_clasificador_ruido/resultados/comparacion_ruido.csv)

| Intensidad de ruido ($r$) | Solo señales limpias | Con aumento de datos | Diferencia |
| :---: | :---: | :---: | :---: |
| `0.00` | 86/90 (95.56 %) | 84/90 (93.33 %) | -2.22 pp |
| `0.05` | 78/90 (86.67 %) | 82/90 (91.11 %) | +4.44 pp |
| `0.10` | 56/90 (62.22 %) | 85/90 (94.44 %) | **+32.22 pp** |
| `0.20` | 45/90 (50.00 %) | 82/90 (91.11 %) | **+41.11 pp** |
| `0.40` | 45/90 (50.00 %) | 45/90 (50.00 %) | 0.00 pp |

<img src="modelos/clasificador_cnn/prueba_clasificador_ruido/resultados/comparacion_ruido.png" alt="Exactitud del detector limpio frente al detector aumentado bajo cinco intensidades de ruido" width="100%">

El detector aumentado obtuvo mayor exactitud en los tres niveles ensayados de $r = 0.05$, $0.10$ y $0.20$. La mayor diferencia fue de **41.11 pp** en $r = 0.20$. En esta comparación también cambió el número de actualizaciones de los pesos por época, de 14 en el detector limpio a 27 en el aumentado. Para atribuir la diferencia exclusivamente a las copias ruidosas haría falta igualar ese número.

En $r = 0.40$, ambos detectores clasificaron **las 90 ventanas como no senoidales**. Acertaron las 45 negativas y omitieron las 45 senoidales, lo que dio **50 % de exactitud y 0 % de sensibilidad** para la clase senoidal.

### Estimación de parámetros y fidelidad ONNX

El estimador se evaluó directamente sobre **45 senoidales de prueba** del conjunto principal. Los errores de frecuencia y amplitud se calcularon como error absoluto medio (MAE). Para la fase se usó la menor distancia angular entre el valor estimado y el real.

| Frecuencia (MAE) | Amplitud (MAE) | Fase (error angular medio) |
| :---: | :---: | :---: |
| **33.81 Hz** | **0.0381** | **80.21°** |

<img src="modelos/estimador_cnn/resultados/comparacion_parametros_estimador.png" alt="Dispersión de frecuencia, amplitud y fase estimadas frente a los valores reales" width="100%">

La exportación se verificó con una prueba independiente. Ambos grafos pasaron `onnx.checker.check_model`. Al comparar las salidas de PyTorch y ONNX Runtime en CPU con tres señales de comprobación, las diferencias absolutas máximas observadas fueron $4.77 \times 10^{-7}$ para la probabilidad del detector y $1.19 \times 10^{-7}$ para las salidas internas del estimador.

---

## Limitaciones y trabajo pendiente

- **Alcance de la simulación.** Las pruebas utilizaron senoidales, cuadradas y triangulares sintéticas. Queda pendiente evaluar capturas de un receptor SDR.
- **Latencia del flujo.** Los 128 ms corresponden a la duración de señal representada por cada ventana. Queda pendiente medir la latencia de extremo a extremo y el rendimiento sostenido del flujo de GNU Radio.
- **Formas de onda en GNU Radio.** Con desplazamiento cero, las fuentes cuadrada y triangular de GNU Radio generan señales entre `0` y `A`. En el conjunto de entrenamiento ambas formas de onda son bipolares, con valores entre `-A` y `+A`. Esta diferencia debe tenerse en cuenta al interpretar las pruebas interactivas.
- **Estimación de fase.** El error angular medio de 80.21° limita la precisión con que se puede recuperar la fase inicial de una ventana.
- **Evaluación conjunta.** Las métricas agregadas corresponden a cada modelo por separado. Los dos ejemplos de extremo a extremo comprueban el funcionamiento del bloque. Queda pendiente medir, en una misma partición de prueba, cuántas senoidales se detectan y con qué error se estiman sus parámetros.

---

## Estructura del repositorio

```text
.
├── configuracion.yml                       # Parámetros de muestreo, ruido, particiones y entrenamiento
├── requirements.txt                        # Dependencias directas de Python
├── docs/
│   ├── figuras/                            # Captura de GNU Radio y recursos gráficos
│   ├── metodologia-y-reproducibilidad.md   # Dataset, arquitectura CNN, entrenamiento y reproducción
│   └── resultados-detallados.md            # Matriz de confusión, PCA, histogramas y verificación ONNX
├── modelos/
│   ├── generador_senales.py                # Generación de ondas senoidales, cuadradas y triangulares
│   ├── ruido.py                            # Ruido gaussiano relativo a la amplitud pico
│   ├── dataset.py                          # Construcción del dataset CSV
│   ├── integracion_modelos.py              # Inferencia encadenada en PyTorch
│   ├── clasificador_cnn/                   # Detector CNN 1D, pesos, evaluación y experimento de ruido
│   └── estimador_cnn/                      # Estimador CNN 1D, pesos, métricas y gráficas
├── onnx/
│   ├── exportacion_onnx.py                 # Exportación dynamo (opset 18) y validación numérica
│   ├── inferencia_onnx.py                  # API de inferencia en CPU con ONNX Runtime
│   └── modelos/                            # Grafos .onnx listos para inferencia
├── gnu_radio/
│   ├── bloque_inferencia_onnx.py           # Bloque síncrono personalizado para GNU Radio
│   ├── clasificacion_senales_senoidales_cnn_onnx.grc
│   └── clasificacion_senales_senoidales_cnn_onnx.py
└── representaciones_visuales/              # Scripts y figuras de inspección del dataset y clasificador
```

---

## Documentación adicional

- [**Metodología, arquitectura y reproducibilidad**](docs/metodologia-y-reproducibilidad.md): formulación de señales, arquitectura capa por capa, entrenamiento en PyTorch, flujo de GNU Radio y guía completa para reproducir experimentos desde el commit de referencia `eaf32df`.
- [**Resultados detallados y verificación**](docs/resultados-detallados.md): evaluación del detector de referencia, matriz de confusión, proyección PCA, distribuciones de error del estimador y pruebas de equivalencia PyTorch vs. ONNX Runtime.

---

## Autoría y contexto académico

- **Autor:** Ángel Enrique Pérez ([@EnriquePerezP](https://github.com/EnriquePerezP))
- **Institución:** Tecnológico Nacional de México — Instituto Tecnológico de Oaxaca
- **Proyecto:** Residencia Profesional de Ingeniería Electrónica
- **Licencia:** Sin licencia definida por el momento (repositorio de carácter académico y experimental).
