# GALAXIA: a hierarchical classifier for astronomical objects

[Versão completa em português](README.md)

An independent, non-profit, open-source research project by Gabriel Zambe and
João Gava Pinheiro, with no institutional affiliation. Given an image, it predicts whether the object is a galaxy, a
nebula or something else, then its type, and it can warn when the image falls
outside the domain it was trained on. The goal is not state-of-the-art accuracy
but a **reproducible, honest baseline** whose limitations are measured.

## Results (held-out test set)

| model | backbone | n | accuracy | macro-F1 |
|---|---|---:|---:|---:|
| Level 1: galaxy / nebula / other | ResNet-50 | 1,048 | 0.9656 | 0.9639 |
| Level 2: galaxy morphology (3 classes) | ResNet-18 | 5,656 | 0.9459 | 0.8998 |
| Level 3: nebula type (4 classes) | EfficientNet-B0 | 411 | 0.8540 | 0.8316 |
| Full cascade, final label | | 1,048 | 0.8941 | |

External benchmark: 0.8764 accuracy on the official 10-class Galaxy10 DECaLS
taxonomy (n = 2,669), the only number here comparable with published work.

## What may be useful to others

- **A nebula catalogue.** 2,737 objects with coordinates, type, field of view
  and provenance, merged and deduplicated from eight published catalogues, plus
  the script that rebuilds the images
  ([data card](docs/dataset/dataset_card.md), in Portuguese).
- **A measured context bias.** With the object blurred, the nebula model keeps
  90% of its accuracy; with only the object visible it keeps 70%. It relies on
  the background, so its accuracy should not be read as nebula recognition. The
  galaxy model behaves the opposite way.
- **An out-of-domain comparison** with no retraining: Mahalanobis distance
  reaches 0.976 AUROC, against 0.764 for energy and 0.727 for maximum softmax
  probability (the API default is still the latter).
- **A survey-shift measurement.** The SDSS-trained galaxy model loses 12.4
  points of balanced accuracy on DECaLS images, compared with a model trained
  on DECaLS.

Full measurements, negative results and known bugs are in
[docs/results.md](docs/results.md) (Portuguese).

## Quick start

Python 3.10+. No GPU is needed for the tests or for the API in mock mode.

```bash
git clone https://github.com/ZambePy/Classifica-o-de-Galaxias.git
cd Classifica-o-de-Galaxias
bash scripts/setup_env.sh        # Windows: scripts\setup_env.ps1
source .venv/bin/activate
pytest
uvicorn astro_classifier.api.main:app   # http://127.0.0.1:8000/docs
```

Images and trained weights are not in the repository. The
[Portuguese README](README.md#reproduzindo-do-zero) lists every step to rebuild
the dataset and retrain the models.

## Citing and licence

See [CITATION.cff](CITATION.cff). Code is [MIT](LICENSE); survey images and
catalogues follow the terms of each source.
