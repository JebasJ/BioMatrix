<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/biomatrix-logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/biomatrix-logo-light.svg">
  <img src="docs/assets/biomatrix-logo-light.svg" width="294" alt="BioMatrix">
</picture>

BioMatrix identifies wildlife in recordings and camera-trap images, then flags unfamiliar signals for field review.

Ooty Hacks 2026 · Mission 02 (Beyond the Canopy) + The Ghost Population bonus<br>
Team TekRex (`OTY178`) · Harris Wilfred C, Yazhini M G, Chandhuru N, Jebas J

[![Live Demo on Modal](https://img.shields.io/badge/Live_Demo-Modal-22C55E?style=flat-square&logo=modal&logoColor=fff)](https://whale2186--biomatrix-web.us-east.modal.run) [![Hugging Face Models](https://img.shields.io/badge/Hugging_Face-BioMatrix--models-FFD21E?style=flat-square&logo=huggingface&logoColor=000)](https://huggingface.co/whale2186/BioMatrix-models)

[Live Demo](https://whale2186--biomatrix-web.us-east.modal.run) · [Results](#results) · [Run locally](#run-locally) · [Models](https://huggingface.co/whale2186/BioMatrix-models) · [Data and licenses](data/README.md) · [Model and media credits](docs/credits.md)

> **Live demo:** [https://whale2186--biomatrix-web.us-east.modal.run](https://whale2186--biomatrix-web.us-east.modal.run)<br>
> Hosted on Modal (scale-to-zero; first visit after idle takes ~10–15s to wake).

## Demo video

<video src="https://github.com/user-attachments/assets/3a61de11-c559-4481-86ff-d7eb1ae463d8" controls width="720"></video>



## Field views

| Field observations | Species and survey evidence |
| :--- | :--- |
| [![Western Ghats satellite map with Field Pulse](docs/screenshots/01-atlas-globe.jpg)](docs/screenshots/01-atlas-globe.jpg) <br> Check weather and dawn recording times near Ooty. | [![Indian Peafowl dossier with iNaturalist player](docs/screenshots/02-species-dossier.jpg)](docs/screenshots/02-species-dossier.jpg) <br> Play a peafowl call. The atlas badge predates vision v2. |
| [![Unfamiliar local image with a leopard suggestion](docs/screenshots/03-vision-global-unlock.jpg)](docs/screenshots/03-vision-global-unlock.jpg) <br> BioCLIP-2 suggests leopard for an unfamiliar image. | [![BirdNET suggests White-throated Kingfisher](docs/screenshots/04-audio-global-unlock.jpg)](docs/screenshots/04-audio-global-unlock.jpg) <br> BirdNET and Perch suggest the same kingfisher. |
| [![Shared SVD4 review queue and spectrogram](docs/screenshots/05-unknown-discovery.jpg)](docs/screenshots/05-unknown-discovery.jpg) <br> Listen to a representative call from a cluster. | [![Ghost Population occupancy chart and CAL field plan](docs/screenshots/06-ghost-population.jpg)](docs/screenshots/06-ghost-population.jpg) <br> Compare survey waves and inspect the 15-site CAL plan. |
| [![Two Indian Peafowl photos fused as Known / Agree](docs/screenshots/07-combine-evidence.jpg)](docs/screenshots/07-combine-evidence.jpg) <br> Two peafowl photos agree at 91.43% confidence (50% weight each). | [![Peafowl and Tiger conflict deferred without forcing a winner](docs/screenshots/08-combine-conflict.jpg)](docs/screenshots/08-combine-conflict.jpg) <br> Peafowl (87%) and tiger (86%) conflict and defer for review. |





## Two-stage open-set triage

```mermaid
flowchart LR
  A["Recordings, photos<br/>and field context"] --> B["1 · Calibrated local models<br/>50 vision and 23 audio species<br/>Noise and conflict checks"]
  B --> C["2 · Pretrained global models<br/>BioCLIP-2, BirdNET 3.0, Perch v2<br/>Optional AnimalCLAP"]
  B --> D["Atlas and field review"]
  C -.-> D
  B --> E["Discovery Studio<br/>Saved alert clusters"]
  B -.-> F["Guarded LoRA v2<br/>Offline evaluation"]
  G["Synthetic surveys"] --> H["Ghost Population<br/>Occupancy and field visits"]
```

- Fusion weighs each sensor's evidence and defers confident disagreements. Global suggestions leave the local decision intact.
- Discovery Studio groups unfamiliar sounds and images without species labels. Reviewers can compare Shared SVD4 with HDBSCAN for audio.
- GBIF sightings and Open-Meteo weather provide field context. Ghost Population separates changes in occupancy from outages and firmware changes.
- The 3D atlas pairs sightings with live iNaturalist recordings. Choose Light, Dark or Auto.

## Results

Top-1 measures the first candidate before the system decides whether to accept it.

| Evaluation | Result |
| :--- | :--- |
| Vision v2 | 92.98% top-1 on the original known images and 93.88% on 10 added Western Ghats species. All 14 leopard images stayed unfamiliar across validation and test. |
| BioCLIP-2 examples | Cosine similarity of 0.741 for leopard and 0.714 for lion |
| Local audio | 81.5% top-1 on 816 aligned Western Ghats windows and 95.8% on 286 timed India windows |
| 18 non-local bird calls | BirdNET 3.0 scored 55.6% top-1 and 88.9% top-3. Perch v2 scored 61.1% top-1. |
| Noise and conflict | 15/17 DEMAND clips rejected. Fusion deferred 17/17 decisive disagreements and 21/60 simulated mismatches overall. |
| Audio discovery | Shared SVD4 reached 61.2% purity, 0.491 pair F1 and 66.3% coverage. |
| Visual discovery | 91.1% purity on 81 matched alerts. Empty-frame pairs fell from 64 to 3. |
| Ghost Population | CAL loss AUC 0.958, Brier 0.056, ECE 0.012. The 30-unit plans cover 19 BLIND, 15 CAL or 23 combined sites. Each MILP gap was 0.0. |
| Qwen 3.5 2B LoRA v2 | 40/40 valid JSON responses, 39/40 passed the explanation guard |
| [Regression checks](evaluation.md#december-24-verification) | Global hints changed 0/377 frozen v1 image decisions. The v5.2 pytest selection passed 124 tests. |

## Adaption Labs

BioMatrix uses [Adaption Labs](https://adaptionlabs.ai/) for dataset adaptation, LoRA adapter training, and optional guarded explanations — never to override calibrated local species decisions:

- **Adaptive Data:** processed `1,650` evidence-instruction examples (`787/1,650` classifications preserved in the export audit).
- **AutoScientist (LoRA v1):** trained the first `Qwen/Qwen3.5-2B` adapter (`0% → 100%` valid 4-key JSON on 40 held-out cases, `62.5% → 87.5%` guarded acceptance, `2.54×` faster; missed `4/4` decisive conflicts, so deterministic fusion stays authoritative).
- **Optional hosted explanations:** when `ADAPTION_API_KEY` is configured and the UI toggle is enabled, prediction evidence goes to hosted Gemma inference behind a local evidence guard (falls back to local rules; disabled with `use_adaption=false`).
- **Local LoRA v2:** trained separately in [src/train_adaption_lora_v2.py](src/train_adaption_lora_v2.py) using the original instructions plus `200` synthetic conflict/out-of-sample examples (`40/40` valid JSON, `39/40` guarded pass; `21/94` validation rows shared original samples with training).

See [audit and evaluation details](evaluation.md#adaption-labs-verification) and [reproduction commands](docs/training.md#adaption-audit-and-export).

## Limits and sources

- Raw Western Ghats top-1 was 16.4% on the original test and 18.2% on reserved recordings. The global models missed the species on all 60 frog clips.
- Vision v2 identified 6/12 new Asian black bear images and accepted 13/64 unfamiliar images as known. The atlas still labels some v2 species, including peafowl, as reference only.
- Fusion v1 stayed active because stricter settings deferred more correct pairs. Global scores are uncalibrated. BLIND labels remain private.
- Adaption Labs processed 1,650 examples and trained LoRA v1. The local v2 experiment reused training evidence in 21/94 validation rows. The app uses local rules or guarded hosted explanations.
- [Model and media credits](docs/credits.md) cover MegaDetector and the other pretrained models. Some reference photos are marked "all rights reserved". Recordings have individual terms. The [organizer surveys](data/README.md#ghost-population-inputs) are synthetic.

## Run locally

Use Python 3.13, `uv`, Node.js 22 with `npm`, and FFmpeg. Weights, survey CSVs and generated reports stay outside Git. Full CUDA/CPU install notes live in [docs/usage.md](docs/usage.md#setup).

### 1. Install dependencies

```sh
uv venv --python 3.13 .venv
# CPU-only PyTorch (for CUDA 12.8, see docs/usage.md#setup)
uv pip install --python .venv/bin/python torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
uv pip install --python .venv/bin/python -r requirements.txt onnxruntime==1.32.0
npm --prefix frontend install
```

### 2. Download models from Hugging Face

Team-trained artifacts (`~92 MiB`) are hosted on [whale2186/BioMatrix-models](https://huggingface.co/whale2186/BioMatrix-models) and verified against `SHA256SUMS.txt`.

```sh
# Preview every source and target path first
.venv/bin/python scripts/download_models.py --dry-run

# Download team-trained artifacts into ./models/
.venv/bin/python scripts/download_models.py

# Optional: also fetch Perch v2 + BirdNET 3.0 upstream audio weights
.venv/bin/python scripts/download_models.py --include-upstream
```

Additional flags: `--include-lora` adds `adaption_lora_v2/`, `--include-animalclap` fetches optional AnimalCLAP (`~594 MB`), and `--dest DIR` overrides `./models/`. Remaining upstream visual encoders (BioCLIP-2, MegaDetector, DINOv2/ResNet18) are fetched or exported separately from their official sources — `--dry-run` prints the exact commands.

When weights live outside `./models/`, set `BIOMATRIX_EXT_MODELS=/path/to/models` (or `BIOMATRIX_VISION_V2=/path/to/bioclip2_v2`).

### 3. Start the app

```sh
# Terminal 1, CPU only
BIOMATRIX_DEVICE=cpu CUDA_VISIBLE_DEVICES="" .venv/bin/python -m uvicorn src.api:app --host 127.0.0.1 --port 8000

# Terminal 2
npm --prefix frontend run dev
```

Open [the atlas](http://127.0.0.1:4173) and check [the API summary](http://127.0.0.1:8000/api/summary). Prefix the backend command with `BIOMATRIX_VISION_VERSION=v1` to use the earlier 40-species model. Turn off "Adaption AI explanation" to keep prediction evidence local.

Run the [tests](docs/usage.md#tests) with `.venv/bin/python -m pytest -q`.

### Ghost Population

Place the [six survey CSVs](docs/usage.md#ghost-population) in `data/ghost_population/`, then generate the dashboard reports.

```sh
.venv/bin/python -m src.ghost_population
```

[Offline batches and call review](docs/usage.md#offline-jsonl-batch) · [Training](docs/training.md) · [Evaluation](evaluation.md)

