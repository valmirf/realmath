# RealMath — Children's Handwritten Mathematics Recognition

Python package for **Handwritten Mathematical Expression Recognition (HMER)** on children's handwriting from real school activities. It provides an end-to-end pipeline: image preprocessing, detection of mathematical regions, and transcription to LaTeX.

This is the software companion to the RealMath dataset and paper.

---

## ⚠️ This repository uses Git LFS

Model weights and statistics files (`*.pth`, `*.pkl`, `*.jpg`, `*.png`) are stored with **Git LFS**. Downloading the repository as a ZIP from GitHub gives you *pointer files of ~130 bytes instead of the actual models*, and the SAM, SAN and CAN models will not load.

Clone properly:

```bash
git lfs install
git clone https://github.com/valmirf/realmath.git
cd realmath
git lfs pull
```

---

## Installation

Requires **Python 3.10 or 3.11**.

```bash
pip install -e .
```

## Pipeline

The pipeline has three stages, composed explicitly:

```
PreprocessorV1  →  detection (YOLO)  →  transcription (LaTeX)
```

### Basic usage

```python
from aiboxlab.stm import Pipeline, PreprocessorV1, Yolov9, SingleTranscriptor
from aiboxlab.stm.resources.SAM import SAM_HORIZONTAL_MODEL_INFOS
from aiboxlab.stm.resources.YOLOv9 import YOLOV9_DETECTION_MODEL_INFOS
import cv2

reader = Pipeline(
    PreprocessorV1(),
    Yolov9(YOLOV9_DETECTION_MODEL_INFOS),
    SingleTranscriptor(SAM_HORIZONTAL_MODEL_INFOS),
)

results = reader([cv2.imread("image.jpg")])
print(results)
```

### Multi-model transcription

The dataset distinguishes three region classes — horizontal expression, vertical expression and isolated number. `MultiModelTranscriptor` routes each detected region to a model specialised for its class:

```python
from aiboxlab.stm import Pipeline, PreprocessorV1, Yolov9, MultiModelTranscriptor
from aiboxlab.stm.resources.YOLOv9 import YOLOV9_DETECTION_MODEL_INFOS
from aiboxlab.stm.resources.SAM import (
    SAM_HORIZONTAL_MODEL_INFOS,
    SAM_VERTICAL_MODEL_INFOS,
    SAM_ISOLATED_MODEL_INFOS,
)
import cv2

reader = Pipeline(
    PreprocessorV1(),
    Yolov9(YOLOV9_DETECTION_MODEL_INFOS, debug=False),
    MultiModelTranscriptor(
        [SAM_HORIZONTAL_MODEL_INFOS, SAM_VERTICAL_MODEL_INFOS, SAM_ISOLATED_MODEL_INFOS],
        debug=True,
    ),
)

images = [cv2.imread(p) for p in ["image.jpg", "image2.png"]]
results = reader(images)
```

## Included models

Weights ship in `aiboxlab/stm/resources/`.

| Model | Task | Import |
|---|---|---|
| YOLOv9 | Detection of mathematical regions | `resources.YOLOv9.YOLOV9_DETECTION_MODEL_INFOS` |
| SAM | Transcription, one model per region class | `resources.SAM.SAM_{HORIZONTAL,VERTICAL,ISOLATED}_MODEL_INFOS` |
| SAN | Syntax-Aware Network | `resources.SAN.SAN_MODEL_INFOS` |
| CAN | Counting-Aware Network | `resources.CAN.CAN_MODEL_INFOS` |
| BTTR | Bidirectionally Trained Transformer | `resources.BTTR.BTTR_MODEL_INFOS` |
| CoMER | Coverage-aware transformer decoder | `resources.COMER.COMER_MODEL_INFOS` |

## Repository layout

```
aiboxlab/stm/
├── preprocess/       # orientation correction and image preparation
├── detection/        # YOLO-based region detection
├── transcription/    # SingleTranscriptor and MultiModelTranscriptor
├── model_loader/     # per-model loading and inference adapters
├── resources/        # model weights, dictionaries, configs
└── scripts/          # vendored upstream model implementations
```

## Dataset

The models were trained and evaluated on **RealMath**, built from children's activity sheets collected in Brazilian public schools.

| Subset | Content | Link |
|---|---|---|
| Detection | 6,822 question images, 11,097 YOLO objects | https://www.kaggle.com/datasets/valmirmacario/realmath-detection-subset |
| Transcription | 10,265 image–LaTeX pairs | https://www.kaggle.com/datasets/valmirmacario/realmath-transcription-subset |

Data are released under **CC BY 4.0**, which is independent of the software licence below.

Reported results: detection reaches mAP@50 of 0.944; transcription reaches an expression recognition rate of 0.7341 with SAM. See the paper for the full comparison.

## Citation

See `CITATION.cff`. If you use this software or the dataset, please cite the paper and the dataset record.

## Licence

This repository is distributed under the **GNU General Public License v3.0** (see `LICENSE`). It embeds third-party model implementations under several licences, and `aiboxlab/stm/model_loader/loadSAM.py` imports code distributed under **GPL-3.0**. See `THIRD_PARTY_NOTICES.md` for the full inventory before redistributing or building on this code.

## Ethics and funding

The data behind these models were collected under a protocol approved by the Research Ethics Committee CEP/EACH, Universidade de São Paulo, **CAAE 73285823.2.0000.5390**, with review by CONEP.

Developed with support from the Fundo Nacional de Desenvolvimento da Educação (FNDE) / Ministério da Educação, Brazil, under **TED 11476**.

Visual Computing Lab, Departamento de Computação, Universidade Federal Rural de Pernambuco (UFRPE).
