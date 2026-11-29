import sys
from pathlib import Path

# Companion evalúa este código en memoria. El flujo generado sí tiene archivo.
if "__file__" in globals():
    carpeta = Path(__file__).resolve().parent
    if (carpeta / "bloque_inferencia_onnx.py").is_file():
        sys.path.insert(0, str(carpeta.parent))

from gnu_radio import bloque_inferencia_onnx


class blk(bloque_inferencia_onnx.BloqueInferenciaONNX):
    """Conecta el flujo de GNU Radio con el detector y estimador ONNX."""

    def __init__(self):
        super().__init__()
