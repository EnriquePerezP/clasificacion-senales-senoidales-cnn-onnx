# Resultados detallados y verificación

Este documento reúne los resultados complementarios del detector de referencia, el estimador de parámetros, las pruebas de extremo a extremo y la verificación de equivalencia numérica entre PyTorch y ONNX Runtime.

---

## 1. Ejemplos de extremo a extremo

Se generaron dos ventanas limpias de 1024 muestras a **550 Hz, amplitud 0.625 y fase inicial de 180°**. Una contiene una senoidal y la otra una cuadrada bipolar. Se usaron las mismas muestras para comprobar la API de Python y el bloque de GNU Radio. La tabla recoge los cinco puertos de GNU Radio, con la probabilidad expresada en porcentaje. [Generador de señales](../modelos/generador_senales.py)

| Forma de onda | Probabilidad senoidal | Decisión | Frecuencia | Amplitud | Fase |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Senoidal | 99.28 % | `1` | 502.81 Hz | 0.533 | 24.39° |
| Cuadrada bipolar | 0.16 % | `0` | 0 Hz | 0 | 0° |

- El detector reconoció la senoidal con una probabilidad de 99.28 %. Para esa misma ventana, el error de fase fue de 155.61°. La cadena en PyTorch produce las mismas estimaciones al redondeo mostrado. [Inferencia en PyTorch](../modelos/integracion_modelos.py)
- Para la cuadrada, la API de Python devuelve un diccionario con la probabilidad senoidal y la decisión. En GNU Radio se conserva esa probabilidad en el primer puerto y se escriben ceros en los tres puertos de parámetros.

### Comprobación con la API de Python

Ejecutar desde la raíz del repositorio con el entorno de inferencia ONNX descrito en el [inicio rápido](../README.md#inicio-rápido).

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

### Comprobación con el bloque de GNU Radio

Ejecutar desde la raíz del repositorio con el Python de **Radioconda**. El flujo procesa las dos ventanas en orden y termina al consumir la última muestra. Cada columna impresa corresponde a un puerto de la tabla anterior.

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

---

## 2. Equivalencia entre PyTorch y ONNX Runtime

Ambos grafos pasaron `onnx.checker.check_model` y la comparación numérica en CPU definida en [`onnx/exportacion_onnx.py`](../onnx/exportacion_onnx.py). El protocolo utiliza tres señales de prueba (senoidal de 100 Hz y amplitud 1.0; senoidal de 1000 Hz y amplitud 0.25; y cuadrada de 100 Hz), evaluando primero una ventana individual y luego el lote de tres con tolerancias absoluta y relativa de $10^{-5}$:

| Salida comparada | Diferencia absoluta máxima observada |
| :--- | :---: |
| Probabilidad del detector aumentado | $4.77 \times 10^{-7}$ |
| Cuatro salidas internas del estimador | $1.19 \times 10^{-7}$ |

### Verificar los grafos distribuidos

Con el entorno completo de PyTorch y ONNX instalado, desde la raíz del repositorio:

```python
import sys
sys.path.insert(0, "onnx")

from exportacion_onnx import comparar_pytorch_onnx, RUTA_DETECTOR_ONNX, RUTA_ESTIMADOR_ONNX
from modelos.integracion_modelos import cargar_sistema

detector, estimador = cargar_sistema()
print(comparar_pytorch_onnx(detector, RUTA_DETECTOR_ONNX, incluir_sigmoid=True))
print(comparar_pytorch_onnx(estimador, RUTA_ESTIMADOR_ONNX))
```

---

## 3. Detector de referencia sobre el CSV principal

Evaluado con [`modelos/clasificador_cnn/evaluacion_modelo.py`](../modelos/clasificador_cnn/evaluacion_modelo.py) sobre las 90 ventanas de prueba con ruido (umbral `0.5`):

- **Exactitud:** 79/90 (**87.78 %**)
- **Sensibilidad (recall):** 40/45 senoidales detectadas (**88.89 %**)
- **Precisión:** 40/46 decisiones positivas correctas (**86.96 %**)
- **Análisis de errores:** las 6 falsas alarmas correspondieron a señales triangulares; las 21 señales cuadradas de la partición se clasificaron correctamente.

![Matriz de confusión y métricas del detector de referencia](../representaciones_visuales/resultados/resumen_evaluacion.png)

*Matriz de confusión (39 VN, 6 FP, 5 FN, 40 VP) y métricas principales sobre la partición de prueba del CSV con ruido.*

### Ejemplos clasificados y espacio de características

![Ejemplos de señales clasificadas por categoría](../representaciones_visuales/resultados/ejemplos_clasificacion.png)

*Primeros 30 ms de un ejemplo por categoría (aciertos, falsa alarma y senoidal omitida). La probabilidad se calcula sobre los 128 ms completos de la ventana.*

![Proyección PCA de las 64 características previas a la decisión](../representaciones_visuales/resultados/espacio_aprendido.png)

*Proyección por componentes principales (PCA) de las 64 características aprendidas antes de la capa lineal final. Las cruces señalan errores; en esta proyección se aprecia el solapamiento entre senoidales y triangulares.*

---

## 4. Evaluaciones adicionales del estimador

Sobre las **45 senoidales de prueba** de su partición ([`modelos/estimador_cnn/evaluacion_modelo.py`](../modelos/estimador_cnn/evaluacion_modelo.py)):

| Métrica | Valor |
| :--- | :---: |
| Error absoluto medio de frecuencia | 33.81 Hz |
| Error absoluto medio de amplitud | 0.0381 unidades |
| Distancia angular mínima media de fase | 80.21° |

![Histogramas de distribución de errores del estimador](../modelos/estimador_cnn/resultados/distribucion_errores_estimador.png)

*Distribución de errores en frecuencia, amplitud y fase. La línea discontinua indica la media de cada distribución.*

![Ejemplo de análisis completo sobre una senoidal de prueba](../modelos/estimador_cnn/resultados/ejemplo_analisis_completo.png)

*Primera senoidal de la partición del estimador (180.38 Hz estimados frente a 182.55 Hz reales; 186.47° frente a 352.81° reales). El visualizador aplica directamente el estimador y anota la probabilidad con el detector de referencia.*
