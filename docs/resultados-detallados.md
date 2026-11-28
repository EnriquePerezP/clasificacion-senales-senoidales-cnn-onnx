# Resultados experimentales

El detector se evaluó con ondas senoidales, cuadradas y triangulares sintéticas. Para medir el error del estimador se usaron ventanas de senoidales con frecuencia, amplitud y fase conocidas. Para comprobar la integración en GNU Radio, también se procesaron dos ventanas de valores conocidos con los modelos ONNX.

## Detección por forma de onda

El detector de referencia se entrenó con el conjunto principal de señales con ruido. La tabla muestra cómo clasificó las 90 ventanas reservadas para prueba con un umbral de 0.5. Cada fila corresponde a la forma de onda que se generó.

| Forma de onda real | Ventanas de prueba | Clasificadas como senoidales | Clasificadas como no senoidales |
| :--- | ---: | ---: | ---: |
| Senoidal | 45 | 40 | 5 |
| Cuadrada | 21 | 0 | 21 |
| Triangular | 24 | 6 | 18 |

El detector acertó en **79 de 90 ventanas (87.78 %)**. De las 45 senoidales reconoció 40 (**88.89 % de sensibilidad**). Emitió 46 decisiones positivas, de las cuales 40 fueron correctas (**86.96 % de precisión**). Las seis falsas alarmas fueron triangulares. [Evaluación del detector](../modelos/clasificador_cnn/evaluacion_modelo.py)

![Matriz de confusión del detector de referencia sobre las 90 ventanas de prueba](../representaciones_visuales/resultados/resumen_evaluacion.png)

Los [ejemplos de clasificación](../representaciones_visuales/resultados/ejemplos_clasificacion.png) muestran los primeros 30 ms de una señal por tipo de acierto o error. El detector tomó cada decisión usando los 128 ms completos. En la [proyección de las características aprendidas](../representaciones_visuales/resultados/espacio_aprendido.png), cada punto representa una ventana y las cruces señalan las clasificaciones incorrectas.

## Efecto del ruido en el detector desplegado

Para GNU Radio se exportó el detector entrenado con señales limpias y copias ruidosas. Se evaluaron las mismas 45 senoidales y 45 señales no senoidales en cada nivel. La intensidad `r` expresa la desviación estándar del ruido como fracción del pico absoluto de la señal limpia.

| Intensidad de ruido (`r`) | Senoidales detectadas de 45 | Senoidales omitidas de 45 | Falsas alarmas en 45 no senoidales |
| ---: | ---: | ---: | ---: |
| 0.00 | 45 | 0 | 6 |
| 0.05 | 45 | 0 | 8 |
| 0.10 | 45 | 0 | 5 |
| 0.20 | 38 | 7 | 1 |
| 0.40 | 0 | 45 | 0 |

En `r = 0.10`, los cinco errores fueron falsas alarmas. En `r = 0.20`, el error más frecuente pasó a ser la omisión de senoidales (7 de los 8 errores). En `r = 0.40`, el detector rechazó todas las ventanas. La exactitud fue del 50 % porque las 45 señales negativas sí se clasificaron correctamente. El README presenta la comparación de ambos entrenamientos en las mismas condiciones. [Comparación con el detector entrenado solo con señales limpias](../README.md#robustez-del-detector-frente-al-ruido)

## Error al estimar frecuencia, amplitud y fase

El estimador recibió directamente **45 senoidales** de su partición de prueba. Para cada ventana se compararon sus tres estimaciones con los valores usados para generar la señal. La media incluye las 45 diferencias absolutas y la mediana es el valor central al ordenarlas. En la fase se usó la distancia angular más corta. [Evaluación del estimador](../modelos/estimador_cnn/evaluacion_modelo.py)

| Parámetro | Error medio | Mediana del error |
| :--- | ---: | ---: |
| Frecuencia | 33.81 Hz | 21.95 Hz |
| Amplitud | 0.0381 | 0.0310 |
| Fase inicial | 80.21° | 72.67° |

En frecuencia, la mitad de las ventanas tuvo un error de unos 22 Hz o menos. En fase, **20 de las 45 estimaciones se desviaron más de 90°**. Esa dispersión se aprecia en el histograma de la derecha. La línea discontinua de cada gráfico señala la media.

![Distribución de los errores de frecuencia, amplitud y fase en 45 senoidales](../modelos/estimador_cnn/resultados/distribucion_errores_estimador.png)

Una de las ventanas ilustra la diferencia entre parámetros. Para una señal de 182.55 Hz, el estimador devolvió 180.38 Hz. En esa misma ventana, la fase real fue de 352.81° y la estimada de 186.47°. [Señal y estimaciones de esa ventana](../modelos/estimador_cnn/resultados/ejemplo_analisis_completo.png)

## Salidas del bloque en GNU Radio

Se introdujeron dos ventanas limpias generadas a **550 Hz, amplitud 0.625 y fase inicial de 180°**. Una contenía una senoidal y la otra una cuadrada bipolar. Ambas pasaron por el detector desplegado. La tabla recoge las cinco salidas del bloque.

| Señal de entrada | Probabilidad senoidal | Decisión | Frecuencia | Amplitud | Fase |
| :--- | ---: | :---: | ---: | ---: | ---: |
| Senoidal | 99.28 % | 1 | 502.81 Hz | 0.533 | 24.39° |
| Cuadrada bipolar | 0.16 % | 0 | 0 Hz | 0 | 0° |

La senoidal fue aceptada. Aun con una probabilidad de detección del 99.28 %, la frecuencia estimada quedó 47.19 Hz por debajo de la real y el error de fase fue de 155.61°. Para la cuadrada, la decisión fue 0. El bloque conservó la probabilidad calculada y escribió ceros en los tres puertos de parámetros al omitir la estimación.

La exportación a ONNX tuvo una comprobación independiente en CPU. Sobre tres señales, la mayor diferencia absoluta entre PyTorch y ONNX Runtime fue de `4.77 × 10⁻⁷` en la probabilidad del detector y de `1.19 × 10⁻⁷` en las salidas internas del estimador. Ambos modelos pasaron la comprobación de estructura del archivo ONNX. [Procedimiento para reproducir las mediciones y las salidas del bloque](metodologia-y-reproducibilidad.md#comprobaciones-con-los-modelos-guardados)
