# Model and media credits

## Recognition and explanations

- [BirdNET 3.0](https://birdnet-team.github.io/birdnet/) and [official checkpoint](https://zenodo.org/records/24362980), Apache 2.0 model license and published acceptable-use terms.
- [BioCLIP-2](https://huggingface.co/imageomics/bioclip-2) (`imageomics/bioclip-2`, ViT-L/14 trained on TreeOfLife-200M, MIT license). The visual tower exports to pure-PyTorch `models/bioclip2_visual.pt`.
- [MegaDetector v1000-larch](https://github.com/agentmorris/MegaDetector/releases/tag/v1000.0) (`md_v1000.0.0-larch.pt`, YOLOv11L), exported to ONNX (`models/megadetector_larch.onnx`) for offline inference.
- [DINOv2](https://github.com/facebookresearch/dinov2), pretrained weights via [timm DINOv2 small](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m) and [timm DINOv2 large reg4](https://huggingface.co/timm/vit_large_patch14_reg4_dinov2.lvd142m), Apache 2.0.
- [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) (rev `15852e8c16360a2fea060d615a32b45270f8a8fc`, Apache 2.0) for offline base-vs-LoRA evaluation against the Adaption AutoScientist adapter.
- TorchVision ResNet18 and Faster R-CNN MobileNet V3 pretrained models.
- Individual dataset licenses and acquisition details are recorded in [data/README.md](../data/README.md).
- [Google Perch v2](https://www.kaggle.com/models/google/bird-vocalization-classifier/tensorFlow2/perch_v2/2), using [Justin Chu's ONNX conversion](https://huggingface.co/Calotriton/perch-v2-onnx/tree/bb0f724ee99fa4e0dc3637d8bbdc6a0e26660480). See the [runtime notes](training.md#compare-perch-and-birdnet).
- [AnimalCLAP](https://huggingface.co/risashinoda/animalclap) and its [dataset](https://huggingface.co/datasets/risashinoda/animalclap-dataset). Audio retrieval with this model is opt-in.
- [Adaption Labs](https://docs.adaptionlabs.ai/) supplied Adaptive Data, hosted Gemma inference and AutoScientist training for the first Qwen adapter. [LoRA v2](../src/train_adaption_lora_v2.py) uses a separate local training run.

## Maps, surveys and photographs

The atlas uses [GBIF](https://www.gbif.org/), [iNaturalist](https://www.inaturalist.org/), Wikipedia and Wikimedia. Satellite views use [Esri World Imagery](https://www.arcgis.com/home/item.html?id=10df2279f9684e4a9f6a7f08febac2a9) and [AWS Terrain Tiles](https://registry.opendata.aws/terrain-tiles/). The relief view uses [Natural Earth](https://www.naturalearthdata.com/). Field Pulse uses [Open-Meteo](https://open-meteo.com/) and [BigDataCloud](https://www.bigdatacloud.com/). The logo uses [Lucide Orbit](https://lucide.dev/icons/orbit). Both SVGs include the ISC notice.

| Material | Attribution and scope |
| --- | --- |
| [Atlas gallery](../frontend/public/data/species_atlas.json) | Each local thumbnail has a source, credit and license. The files include iNaturalist CC BY and CC0 photographs and WCS Camera Traps images from LILA BC under CDLA Permissive 1.0. Remote entries include images marked all rights reserved and Wikimedia references with file-specific terms. |
| [Activity portraits](../frontend/public/data/activity_portraits.json) | This local collection includes center crops. Ten originals are marked all rights reserved and six carry CC BY-NC-ND. Check permission for distribution and cropping before sharing. Other portraits include noncommercial and share-alike terms. |
| Vision v2 training photos | The separate iNaturalist research cache includes photos without a recorded license. It stays outside Git. |
| Field sounds | The player streams iNaturalist clips with individual credits. Available tracks and rights vary, including all rights reserved. A matching local sample can play when online audio is unavailable. |
| Background noise | [DEMAND](https://zenodo.org/records/1227121) by Joachim Thiemann, Nobutaka Ito and Emmanuel Vincent. See the [noise controls](../data/README.md#noise-and-bird-presence-controls). |
| Ghost Population | Team HackHere supplied the [synthetic survey tables](../data/README.md#ghost-population-inputs). The site IDs and species codes belong to that exercise. |

## Screenshot sources

The captures retain the interface credits. They contain no playable audio.

- The peafowl dossier shows [Cloudtail the Snow Leopard's photo](https://www.inaturalist.org/photos/165318600) (CC BY-NC-ND) and [@lavender0909's recording](https://static.inaturalist.org/sounds/2257397.mp3) (CC BY-NC). The description links to [Wikipedia](https://en.wikipedia.org/wiki/Indian_peafowl).
- The leopard example uses an external test photo. The local copy lacks an author, source URL and license. Confirm permission or replace this capture before public distribution.
- The kingfisher spectrogram uses Sonal Teotia's `karnataka_20240615_6ed79f4b` from [India Ecoacoustics Type A](https://zenodo.org/records/18743214), CC BY-NC 4.0.
- The discovery spectrogram shows `5-200339-A-1.wav` from Karol J. Piczak's [ESC-50](https://github.com/karolpiczak/ESC-50), source [Freesound 200339](https://freesound.org/s/200339/). The [data inventory](../data/README.md#source-inventory) distinguishes ESC-10 from the wider collection.
