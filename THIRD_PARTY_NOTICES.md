# Third-party code and licences

This package embeds upstream implementations of several HMER models under `aiboxlab/stm/scripts/`. They are **not** merely archived alongside the code — the loaders in `aiboxlab/stm/model_loader/` import them directly at runtime:

| Loader | Imports from | Licence of the imported code |
|---|---|---|
| `loadSAM.py` | `aiboxlab.stm.scripts.SAM` | **GPL-3.0** |
| `loadSAN.py` | `aiboxlab.stm.scripts.SAN` | **No licence file present** |
| `loadCAN.py` | `aiboxlab.stm.scripts.CAN` | MIT (Copyright © 2022 Bohan Li) |
| `loadBTTR.py` | `aiboxlab.stm.scripts.BTTR` | MIT (template, copyright line unfilled) |
| `loadCOMER.py` | `aiboxlab.stm.scripts.CoMER` | Includes `lgeval/`, Copyright © Richard Zanibbi (custom terms) |
| `loadYOLOesb.py` | `aiboxlab.stm.scripts.YOLOesb` | No licence file present |

## Why this matters

**GPL-3.0 is copyleft.** Because `loadSAM.py` imports GPL-3.0 code, the combined work is generally understood to be a derivative work subject to GPL-3.0 terms when distributed. Publishing this repository under a permissive licence such as MIT would misrepresent the terms under which recipients may use it.

**Code without a licence is "all rights reserved" by default.** The vendored SAN and YOLOesb directories carry no licence file. Strictly, redistribution of those directories is not authorised until their terms are established with the upstream authors.

**The `ultralytics` dependency is AGPL-3.0.** It is declared in `pyproject.toml` and used for YOLO detection. AGPL adds a network-use provision on top of GPL copyleft. Weights trained with ultralytics tooling are commonly treated as carrying the same considerations.

## Options

Three defensible paths, in increasing order of effort:

**1. License the repository GPL-3.0.** Simplest and safest. Consistent with the strongest copyleft already present. Cost: downstream industrial users who avoid copyleft will not adopt it, which for a research artefact is usually acceptable.

**2. Remove the vendored implementations and depend on upstream.** Keep only original code — `preprocess/`, `detection/`, `transcription/`, `model_loader/`, `entities.py`, `returnClass.py`, `utils.py`, `Pipeline` — and install SAM, SAN, CAN, BTTR and CoMER from their own repositories. Original code could then carry a permissive licence. Cost: significant refactoring, and does not resolve the ultralytics AGPL question.

**3. Establish terms with upstream authors.** Contact the SAN and YOLOesb authors for explicit permission, and confirm the SAM terms. Slowest, but the only route to a clean permissive release.

## Recommendation

Option 1 for the paper's camera-ready. It is honest, immediate, and costs the project nothing in a research context. The decision should be recorded with the lab coordination rather than made unilaterally, since it binds how anyone may build on the work.

The **dataset licence is separate and unaffected**: RealMath data remain under CC BY 4.0. Software copyleft does not propagate to data.
