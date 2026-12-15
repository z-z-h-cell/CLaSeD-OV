# CLaSeD-OV

Official code release for **Beyond the Last-Layer Bottleneck: Cross-Layer Semantic Decoding for Training-Free Open-Vocabulary Remote Sensing Segmentation**.

## Abstract

Open-vocabulary remote sensing semantic segmentation aims to assign pixel-level labels to arbitrary textual categories beyond predefined land-cover taxonomies. Recent training-free frameworks built on frozen segmentation foundation models such as SAM 3 combine prompt-conditioned semantic and instance decoding, yet rely solely on final-layer visual tokens that lose fine spatial detail in complex geospatial scenes. We propose **CLaSeD-OV**, a parameter-free inference framework that introduces *Cross-Layer Visual Feature Fusion* inside the frozen SAM 3 backbone, integrating spatially informative intermediate-layer tokens with semantically discriminative final-layer tokens prior to prompt-conditioned dual-head decoding in a single forward pass. To support flexible accuracy–efficiency trade-offs without trainable parameters, we further formulate two lightweight, optional extensions: *Multi-Exposure View Aggregation* across brightness-scaled views to enhance recall under illumination variations, and *Laplacian-Guided Spatially Varying Background Threshold Modulation*, which strictly preserves foreground inter-class ordering while lowering the effective background rejection threshold near high-gradient contours. Across 20 benchmarks, CLaSeD-OV achieves **48.0** average mIoU on the twelve remote sensing datasets, outperforming frozen instance-only SAM 3 by **9.9** points and SegEarth-OV3 by **1.1** points, while generalizing effectively to extraction tasks and natural-image segmentation (**72.4** average mIoU).

## Highlights

- **Training-free & zero-parameter**: Keeps SAM 3 (`sam3.pt`, PE-L+/14) completely frozen with deterministic inference.
- **Cross-layer visual feature fusion**: Query-independent fusion of intermediate-layer spatial tokens and final-layer semantic tokens prior to prompt-conditioned dual-head decoding.
- **Deployment-oriented variants**:
  - **`CLaSeD-OV-S` (1-view)**: Single-view inference with `+2.0%` latency overhead and identical peak VRAM.
  - **`CLaSeD-OV` (3-view)**: Adds exposure-diversified views `(1.0, 1.2, 0.8)` for maximum accuracy under challenging illumination.
- **Fully configurable via `configs/base_config.py` and `--cfg-options`**: No hard-coded layers, weights, exposure factors, or Laplacian coefficients.

## Method Overview

<p align="center">
  <img src="figs/CLaSeD-OV.png" width="900">
</p>

<p align="center">
  <a href="figs/CLaSeD-OV.pdf">High-resolution PDF</a>
</p>

## Installation

Verified environment (PyTorch 2.4.0 + CUDA 12.1, Python 3.10):

```bash
conda create -n clased-ov python=3.10 -y
conda activate clased-ov

pip install torch==2.4.0+cu121 torchvision==0.19.0+cu121 --index-url https://download.pytorch.org/whl/cu121
pip install -U openmim
mim install mmengine==0.10.7
mim install mmcv==2.2.0
pip install mmsegmentation==1.2.2
pip install -r requirements.txt
```

The frozen SAM 3 image checkpoint (`sam3.pt`, PE-L+/14) is not included. Please obtain it from an official or otherwise authorized source, follow the applicable SAM 3 license and checkpoint terms, and place it at:

```text
weights/sam3/sam3.pt
```

Datasets, checkpoints, and generated files are ignored by Git.

## Data Layout

Datasets are expected under `data/` by default.

| Dataset | Config | Default Root | Images | Masks |
| --- | --- | --- | --- | --- |
| CHN6-CUG | `configs/cfg_chn6-cug.py` | `data/CHN6-CUG` | `CHN6-CUG/image_cvt` | `CHN6-CUG/label_cvt` |
| Pascal Context 59 | `configs/cfg_context59.py` | `data/VOCdevkit/VOC2010` | `JPEGImages` | `SegmentationClassContext` |
| Pascal Context 60 | `configs/cfg_context60.py` | `data/VOCdevkit/VOC2010` | `JPEGImages` | `SegmentationClassContext` |
| DLRSD | `configs/cfg_dlrsd.py` | `data/DLRSD` | `img_dir/val` | `ann_dir/val` |
| FloodNet | `configs/cfg_floodnet.py` | `data/FlodNet` | `val/val-org-img` | `val/val-label-img` |
| iSAID | `configs/cfg_iSAID.py` | `data/iSAID` | `img_dir/val` | `ann_dir/val` |
| Inria | `configs/cfg_inria.py` | `data/inria` | `img_dir/split_test` | `ann_dir/split_test` |
| LoveDA | `configs/cfg_loveda.py` | `data/LoveDA` | `img_dir/val` | `ann_dir/val` |
| Massachusetts Building | `configs/cfg_massachusetts_building.py` | `data/mass_building` | `images` | `label` |
| Massachusetts Road | `configs/cfg_massachusetts_road.py` | `data/mass_roads` | `images` | `label_cvt` |
| OpenEarthMap | `configs/cfg_openearthmap.py` | `data/OpenEarthMap/OpenEarthMap` | `img_dir/val` | `ann_dir/val` |
| Potsdam | `configs/cfg_potsdam.py` | `data/potsdam` | `img_dir/val` | `ann_dir/val` |
| RescueNet | `configs/cfg_rescuenet.py` | `data/RescueNet` | `test-org-img` | `test-label-img` |
| UAVid | `configs/cfg_uavid.py` | `data/UAVid` | `img_dir/test` | `ann_dir/test` |
| UDD5 | `configs/cfg_udd5.py` | `data/UDD5` | `val/src` | `val/gt` |
| Vaihingen | `configs/cfg_vaihingen.py` | `data/vaihingen` | `img_dir/val` | `ann_dir/val` |
| VDD | `configs/cfg_vdd.py` | `data/VDD` | `test/src` | `test/gt` |
| Pascal VOC 20 | `configs/cfg_voc20.py` | `data/VOCdevkit/VOC2012` | `JPEGImages` | `SegmentationClass` |
| Pascal VOC 21 | `configs/cfg_voc21.py` | `data/VOCdevkit/VOC2012` | `JPEGImages` | `SegmentationClass` |
| WHDLD | `configs/cfg_whdld.py` | `data/WHDLD` | `Images` | `Labels` |

## Evaluation & Reproducing Paper Results

All core hyperparameters are configured in `configs/base_config.py` and can be overridden directly from the CLI via `--cfg-options`:

- **Full 3-view `CLaSeD-OV` (default)**:
```bash
python eval.py configs/cfg_loveda.py
```

- **Single-view `CLaSeD-OV-S` (`+2.0%` latency)**:
```bash
python eval.py configs/cfg_loveda.py --cfg-options model.exposure_factors="(1.0,)"
```

- **Final-layer-only `SegEarth-OV3` baseline under strictly matched config**:
```bash
python eval.py configs/cfg_loveda.py --cfg-options \
  model.fusion_alpha=1.0 \
  model.exposure_factors="(1.0,)" \
  model.laplacian_lambda=0.0
```

- **Layer-fusion weight sweep & alternative layer indices**:
```bash
# Sweep fusion_alpha in {0.0, 0.5, 0.6, 0.7, 0.8, 1.0}
python eval.py configs/cfg_loveda.py --cfg-options model.fusion_alpha=0.7 model.exposure_factors="(1.0,)"

# Three-layer fusion (Layers 8, 24, 32 -> 0-based indices 7, 23, 31)
python eval.py configs/cfg_loveda.py --cfg-options \
  model.fusion_layers="(7,23,31)" \
  model.fusion_weights="(0.1,0.2,0.7)"
```

- **Multi-exposure aggregation & Laplacian ablation**:
```bash
python eval.py configs/cfg_loveda.py --cfg-options model.exposure_agg=mean
python eval.py configs/cfg_loveda.py --cfg-options model.exposure_agg=lse
python eval.py configs/cfg_loveda.py --cfg-options model.laplacian_lambda=0.0
```

- **Save offline predictions**:
```bash
python eval.py configs/cfg_loveda.py --out work_dirs/loveda_predictions
```

Evaluation writes results to `work_dirs/<config_name>/results.txt` and `results.xlsx`.

## Results (20 Benchmarks)

Semantic segmentation results are reported as mIoU (%). Remote sensing extraction results are reported as foreground-class IoU (%). Best training-free results are in **bold**.

<p align="center">
  <img src="figs/selected_methods_radar.png" width="650">
</p>

<p align="center">
  <a href="figs/selected_methods_radar.pdf">High-resolution PDF</a>
</p>

### 1. Remote Sensing Semantic Segmentation (12 Datasets, mIoU %)

| Method | Source | OpenEarthMap | LoveDA | WHDLD | Potsdam | RescueNet | UAVid | DLRSD | VDD | FloodNet | iSAID | Vaihingen | UDD5 | Avg. |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CLIP | ICML'21 | 12.0 | 12.4 | 12.8 | 15.6 | 10.3 | 10.9 | 14.6 | 14.2 | 16.2 | 7.5 | 10.8 | 9.5 | 12.2 |
| MaskCLIP | ECCV'22 | 25.1 | 27.8 | 17.7 | 33.9 | 13.9 | 28.6 | 14.0 | 32.9 | 26.2 | 14.5 | 29.9 | 32.4 | 24.7 |
| SCLIP | ECCV'24 | 29.3 | 30.4 | 18.6 | 39.6 | 15.4 | 31.4 | 19.7 | 37.9 | 27.1 | 16.1 | 35.9 | 38.7 | 28.3 |
| GEM | CVPR'24 | 33.9 | 31.6 | 17.1 | 39.1 | 15.9 | 33.4 | 19.7 | 39.5 | 28.3 | 17.7 | 36.4 | 41.2 | 29.5 |
| ClearCLIP | ECCV'24 | 31.0 | 32.4 | 17.2 | 42.0 | 15.0 | 36.2 | 19.0 | 39.3 | 26.7 | 18.2 | 36.2 | 41.8 | 29.6 |
| ProxyCLIP | ECCV'24 | 38.9 | 34.3 | 24.7 | 49.0 | 14.9 | 35.8 | 34.9 | 47.8 | 35.0 | 21.8 | 47.5 | 40.8 | 35.5 |
| SegEarth-OV | CVPR'25 | 40.3 | 36.9 | 27.0 | 48.5 | 18.6 | 42.5 | 21.2 | 45.3 | 34.9 | 21.7 | 40.0 | 50.6 | 35.6 |
| CorrCLIP | ICCV'25 | 32.9 | 36.9 | 25.1 | 51.9 | 15.7 | 38.3 | 24.0 | 47.3 | 34.8 | 25.5 | 47.0 | 46.1 | 35.5 |
| SAM 3 | ICLR'26 | 42.9 | 35.4 | 19.0 | 55.6 | 18.3 | 50.2 | 24.5 | 55.3 | 28.0 | 24.0 | 44.9 | 59.1 | 38.1 |
| SegEarth-OV3 | TIP'26 | 42.9 | 47.4 | 38.2 | 57.8 | 25.0 | 54.7 | 36.0 | **64.5** | 36.8 | 27.6 | 60.8 | 71.7 | 46.9 |
| **CLaSeD-OV** | **Ours** | **47.7** | **47.7** | **38.6** | **58.2** | **25.6** | **55.1** | **37.4** | 64.3 | **38.2** | **28.3** | **61.9** | **72.7** | **48.0** |

### 2. Remote Sensing Extraction (4 Datasets, Foreground IoU %)

| Method | Massachusetts-B | Inria | CHN6-CUG | Massachusetts-R |
| --- | :---: | :---: | :---: | :---: |
| CLIP | 25.1 | 19.6 | 7.7 | 4.9 |
| MaskCLIP | 28.8 | 33.4 | 28.1 | 10.6 |
| GEM | 27.3 | 28.5 | 13.4 | 5.1 |
| SCLIP | 26.6 | 34.9 | 21.1 | 7.4 |
| ClearCLIP | 27.4 | 39.0 | 25.5 | 6.4 |
| SegEarth-OV | 32.0 | 44.6 | 35.4 | 11.5 |
| SegEarth-OV3 | 33.4 | 72.4 | 49.6 | 27.7 |
| **CLaSeD-OV** | **35.5** | **72.5** | **49.7** | **30.2** |

### 3. Natural-Image Semantic Segmentation (4 Datasets, mIoU %)

| Method | Source | VOC21 | VOC20 | PC60 | PC59 | Avg. |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| CLIP | ICML'21 | 11.5 | 41.9 | 4.4 | 9.2 | 16.8 |
| MaskCLIP | ECCV'22 | 38.8 | 74.9 | 23.6 | 26.4 | 40.9 |
| ClearCLIP | ECCV'24 | 51.8 | 80.9 | 32.6 | 35.9 | 50.3 |
| SCLIP | ECCV'24 | 59.1 | 80.4 | 30.4 | 34.2 | 51.0 |
| ProxyCLIP | ECCV'24 | 61.3 | 80.3 | 35.3 | 39.1 | 54.0 |
| LaVG | ECCV'24 | 62.1 | 82.5 | 31.6 | 34.7 | 52.7 |
| CLIPtrase | ECCV'24 | 53.0 | 81.2 | 30.8 | 34.9 | 50.0 |
| NACLIP | WACV'25 | 64.1 | 83.0 | 35.0 | 38.4 | 55.1 |
| CASS | CVPR'25 | 65.8 | 87.8 | 36.7 | 40.2 | 57.6 |
| SC-CLIP | TIP'25 | 64.6 | 84.3 | 36.8 | 40.1 | 56.5 |
| CLIPer | ICCV'25 | 65.9 | 85.2 | 37.6 | 41.7 | 57.6 |
| CorrCLIP | ICCV'25 | 74.8 | 88.8 | 44.2 | 48.8 | 64.2 |
| RF-CLIP | AAAI'26 | 67.2 | 87.0 | 37.9 | 41.4 | 58.4 |
| SAM 3 | ICLR'26 | 79.1 | 96.2 | 42.9 | 50.7 | 67.2 |
| SegEarth-OV3 | TIP'26 | 79.8 | 96.9 | 50.9 | 58.9 | 71.6 |
| **CLaSeD-OV** | **Ours** | **81.2** | **97.2** | **51.3** | **59.7** | **72.4** |

## License

The original CLaSeD-OV code and documentation are released under the Apache License 2.0. See `LICENSE`.

The `sam3/` directory is derived from Meta SAM 3 materials and remains subject to Meta's SAM License. A local copy is provided in `SAM_LICENSE`. SAM 3 checkpoint weights are not included and must be obtained from an official or otherwise authorized source. See `THIRD_PARTY_NOTICES.md` for third-party license notes.

## Notes

- Datasets and SAM 3 checkpoints are not included.
- `weights/sam3/sam3.pt`, `results.xlsx`, `work_dirs/`, `show_dir/`, and Python cache files are ignored by Git.
- This project builds on SAM 3 and the OpenMMLab segmentation stack. Please follow upstream licenses and checkpoint usage terms.
