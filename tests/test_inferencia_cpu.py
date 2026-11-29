from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "onnx"))

from inferencia_onnx import analizar_senal_onnx, cargar_sistema_onnx
from modelos.generador_senales import generar_cuadrada, generar_senoidal


class PruebaInferenciaCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector, cls.estimador = cargar_sistema_onnx()

    def test_senoidal_de_la_demo(self):
        for sesion in (self.detector, self.estimador):
            self.assertEqual(sesion.get_providers(), ["CPUExecutionProvider"])

        _, muestras = generar_senoidal(550, 0.625, 180)
        resultado = analizar_senal_onnx(muestras, self.detector, self.estimador)

        self.assertTrue(resultado["es_senoidal"])
        self.assertAlmostEqual(resultado["probabilidad_senoidal"], 0.9928, delta=0.0001)
        self.assertAlmostEqual(resultado["frecuencia_hz"], 502.81, delta=0.02)
        self.assertAlmostEqual(resultado["amplitud"], 0.533, delta=0.001)
        self.assertAlmostEqual(resultado["fase_grados"], 24.39, delta=0.02)

    def test_cuadrada_se_rechaza(self):
        _, muestras = generar_cuadrada(550, 0.625, 180)
        resultado = analizar_senal_onnx(muestras, self.detector, self.estimador)

        self.assertFalse(resultado["es_senoidal"])
        self.assertEqual(set(resultado), {"es_senoidal", "probabilidad_senoidal"})
        self.assertLess(resultado["probabilidad_senoidal"], 0.5)
