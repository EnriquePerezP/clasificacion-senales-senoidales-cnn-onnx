<div align="center">

# Clasificación de señales senoidales con CNN y ONNX Runtime

Detección de senoidales y estimación de frecuencia, amplitud y fase en GNU Radio mediante dos CNN 1D que se ejecutan en CPU.

[**Ejecutar la demo**](#inicio-rápido) · [**Ver resultados**](#resultados)

<img src="docs/figuras/demo-cpu.png" alt="Simulación en GNU Radio con una senoidal de 500 Hz. El gráfico muestra seis ciclos en 12 ms. Debajo se leen las cinco salidas del bloque ONNX." width="100%">

</div>

La captura muestra 12 ms de una senoidal simulada de 500 Hz. Para cada decisión, el bloque analiza 1024 muestras a 8 kHz, equivalentes a 128 ms de señal. [Ver la interfaz con sus controles](docs/figuras/inferencia-gnu-radio.png)

En la prueba con ruido gaussiano, el **detector desplegado** acertó **82 de 90 ventanas** con ruido relativo `r = 0.20`. Al subir a `r = 0.40`, dejó de detectar senoidales (**0 de 45**). La intensidad `r` es la desviación estándar del ruido dividida entre el valor pico absoluto de la señal limpia. [Consultar el barrido de ruido](#robustez-del-detector-frente-al-ruido)

## Descripción general

Este proyecto se desarrolló durante la residencia profesional de Ingeniería Electrónica en el Instituto Tecnológico de Oaxaca, en el marco del trabajo sobre **radio definida por software (SDR) cognitiva con inteligencia artificial**. Se implementó un bloque en GNU Radio que utiliza dos redes convolucionales unidimensionales (CNN 1D) para reconocer señales senoidales y estimar sus parámetros. El bloque se evaluó en simulación con ondas senoidales, cuadradas y triangulares.

El **detector** recibe una ventana de 1024 muestras reales. Si la probabilidad senoidal alcanza el umbral de 0.5, el **estimador** calcula la frecuencia, la amplitud y la fase al comienzo de esa ventana. Los modelos se entrenaron en PyTorch y se exportaron a ONNX. Tanto la API de Python como el bloque síncrono de GNU Radio ejecutan la inferencia en CPU con **ONNX Runtime**.

| Parámetro | Especificación |
| :--- | :--- |
| Ventana de entrada | 1024 muestras reales (`float32`), muestreo a 8 kHz (128 ms por ventana) |
| Clases evaluadas | Senoidal (clase positiva) frente a cuadrada y triangular (clase negativa) |
| Rangos de generación | Frecuencia: 100–1000 Hz · Amplitud: 0.25–1.0 · Fase: 0°–360° |
| Modelos desplegados | Detector CNN 1D (14 369 parámetros) + Estimador CNN 1D (80 484 parámetros) |
| Ejecución de los modelos | ONNX Runtime en CPU (`CPUExecutionProvider`), con modelos ONNX exportados en opset 18 |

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

Salida de referencia con los modelos incluidos y una senoidal de 550 Hz, amplitud 0.625 y fase inicial de 180°.

```text
Inferencia realizada únicamente con ONNX Runtime
Probabilidad senoidal: 99.28%
Resultado: señal senoidal
Frecuencia estimada: 502.81 Hz (real 550.00 Hz)
Amplitud estimada: 0.533 (real 0.625)
Fase estimada: 24.39 grados (real 180.00 grados)
```

Para comprobar también el rechazo de una señal cuadrada, ejecuta `python -m unittest discover -s tests -v` desde la raíz del proyecto.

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

Para editar el diagrama de bloques en Companion, ejecuta el siguiente comando en el mismo **radioconda Prompt**, con la raíz del proyecto en `PYTHONPATH`.

```bat
gnuradio-companion gnu_radio/clasificacion_senales_senoidales_cnn_onnx.grc
```

La interfaz permite alternar entre onda senoidal, cuadrada y triangular, variar frecuencia, amplitud y nivel de ruido gaussiano, y observar la señal temporal junto con las cinco salidas del bloque (`probabilidad`, `decisión`, `frecuencia`, `amplitud` y `fase`).

---

## Arquitectura

<img src="docs/figuras/bloques-gnu-radio.png" alt="Diagrama de GNU Radio Companion. La señal y el ruido se suman, Stream to Vector agrupa 1024 muestras y el bloque Detector y estimador ONNX entrega cinco salidas." width="100%">

El detector asigna a cada ventana una probabilidad `p` entre 0 y 1 de que la señal sea senoidal. Los cinco puertos del bloque entregan, en orden, **probabilidad, decisión, frecuencia, amplitud y fase**. Cuando la decisión es `0`, el primer puerto conserva la probabilidad calculada y los tres puertos de parámetros toman el valor cero.

```mermaid
flowchart TD
    S["Señal real a 8 kHz"] --> V["Stream to Vector (1024 muestras)"]
    V --> D["Detector"]
    D --> G{"¿p ≥ 0.5?"}
    G -- "Sí" --> E["Estimador"]
    G -- "No" --> O1["Salida (p, 0, 0, 0, 0)"]
    E --> O2["Salida (p, 1, frecuencia, amplitud, fase)"]

    classDef entrada fill:#164E63,stroke:#67E8F9,color:#FFFFFF,stroke-width:2px
    classDef detector fill:#1E3A8A,stroke:#93C5FD,color:#FFFFFF,stroke-width:2px
    classDef decision fill:#713F12,stroke:#FCD34D,color:#FFFFFF,stroke-width:2px
    classDef estimacion fill:#065F46,stroke:#6EE7B7,color:#FFFFFF,stroke-width:2px
    classDef rechazo fill:#334155,stroke:#CBD5E1,color:#FFFFFF,stroke-width:2px
    class S,V entrada
    class D detector
    class G decision
    class E,O2 estimacion
    class O1 rechazo
```

### Qué hacen el detector y el estimador

| Modelo | Qué recibe | Qué devuelve por ventana |
| :--- | :--- | :--- |
| **Detector** · [archivo ONNX](onnx/modelos/detector_senoidal_cnn_ruido.onnx) | Las 1024 muestras de la señal. | Un valor entre 0 y 1 que indica la probabilidad de que sea senoidal. |
| **Estimador** · [archivo ONNX](onnx/modelos/estimador_parametros_cnn.onnx) | Las mismas 1024 muestras, cuando el detector acepta la ventana. | Cuatro valores que el bloque convierte en frecuencia (Hz), amplitud y fase (grados). Dos de esos valores representan el seno y el coseno de la fase. |

En ambos modelos ONNX, la entrada `muestras` tiene la forma `(B, 1, 1024)`. **`B` es la cantidad de ventanas que se procesan juntas** en una llamada al modelo. El `1` indica un único canal y `1024` es la cantidad de muestras de ese canal por ventana. El bloque de GNU Radio envía una ventana a la vez al modelo, por lo que usa `B = 1`. Los nombres y dimensiones de las salidas se detallan en la [metodología](docs/metodologia-y-reproducibilidad.md#exportación-a-onnx).

---

## Resultados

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

### Detector de referencia

El detector entrenado con el conjunto principal de señales con ruido acertó **79 de 90 ventanas de prueba (87.78 %)**. Detectó 40 de las 45 senoidales. Las seis falsas alarmas correspondieron a señales triangulares. [Matriz de confusión y resultados por forma de onda](docs/resultados-detallados.md#detección-por-forma-de-onda)

### Estimación de parámetros y fidelidad ONNX

El estimador se evaluó directamente sobre **45 senoidales de prueba** del conjunto principal. Los errores de frecuencia y amplitud se calcularon como error absoluto medio (MAE). Para la fase se usó la menor distancia angular entre el valor estimado y el real.

| Frecuencia (MAE) | Amplitud (MAE) | Fase (error angular medio) |
| :---: | :---: | :---: |
| **33.81 Hz** | **0.0381** | **80.21°** |

<img src="modelos/estimador_cnn/resultados/comparacion_parametros_estimador.png" alt="Dispersión de frecuencia, amplitud y fase estimadas frente a los valores reales" width="100%">

La exportación se verificó con una prueba independiente. Ambos grafos pasaron `onnx.checker.check_model`. Al comparar las salidas de PyTorch y ONNX Runtime en CPU con tres señales de comprobación, las diferencias absolutas máximas observadas fueron $4.77 \times 10^{-7}$ para la probabilidad del detector y $1.19 \times 10^{-7}$ para las salidas internas del estimador.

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

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.15](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ONNX Runtime CPU](https://img.shields.io/badge/ONNX%20Runtime-CPU-005CED?style=flat&logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![GNU Radio 3.10](https://img.shields.io/badge/GNU%20Radio-3.10.12-FF6905?style=flat)](https://www.gnuradio.org/)

- [**Metodología, arquitectura y reproducibilidad**](docs/metodologia-y-reproducibilidad.md): formulación de señales, arquitectura capa por capa, entrenamiento en PyTorch, flujo de GNU Radio y guía completa para reproducir experimentos desde el commit de referencia `eaf32df`.
- El análisis experimental desglosa las falsas alarmas, las senoidales omitidas al añadir ruido, los errores de estimación y las cinco salidas del bloque ante dos señales conocidas. [**Resultados experimentales**](docs/resultados-detallados.md)

---

## Autoría y contexto académico

- **Autor:** Ángel Enrique Pérez ([@EnriquePerezP](https://github.com/EnriquePerezP))
- **Institución:** Tecnológico Nacional de México — Instituto Tecnológico de Oaxaca
- **Proyecto:** Residencia Profesional de Ingeniería Electrónica
- **Licencia:** Sin licencia definida por el momento (repositorio de carácter académico y experimental).
