"""Deteccao de imagens fora do dominio de treino.

Tres metodos, em ordem de quanto do modelo eles olham:

    msp          probabilidade maxima depois do softmax. Baseline da area.
    energy       log-sum-exp dos logits, antes de normalizar.
    mahalanobis  distancia no espaco de features do penultimo layer.

Nenhum exige retreino: todos leem um modelo ja treinado. Compare os tres com
`scripts/compare_ood.py`.
"""

from importlib import import_module

from astro_classifier.ood.msp import OODDetector, calibrate_threshold, evaluate_detector

__all__ = [
    "OODDetector",
    "calibrate_threshold",
    "evaluate_detector",
    "energy_score",
    "confidence_from_energy",
    "MahalanobisDetector",
    "extract_features",
]

# energy e mahalanobis exigem PyTorch; o msp, so numpy. Importar os tres aqui
# fazia `import astro_classifier.ood.msp` falhar sem o PyTorch - que e como o
# CI roda. Por isso os dois primeiros so carregam quando alguem os pede.
_TARDIOS = {
    "energy_score": "energy",
    "confidence_from_energy": "energy",
    "MahalanobisDetector": "mahalanobis",
    "extract_features": "mahalanobis",
}


def __getattr__(nome: str):
    if nome in _TARDIOS:
        return getattr(import_module(f"{__name__}.{_TARDIOS[nome]}"), nome)
    raise AttributeError(f"module {__name__!r} has no attribute {nome!r}")
