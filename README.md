# 🛰️ Semantic Segmentation of Remote Sensing Images

An interactive web application for testing semantic segmentation models trained on high-resolution aerial and satellite imagery.

## Overview

This app allows you to:
- Perform semantic segmentation on aerial images (LandCover.ai, 25–50 cm/px) and satellite images (reBEN / BigEarthNet, 10 m/px)
- Evaluate the effect of spatial resolution degradation on segmentation quality (from native resolution down to 10 m/px, without artificial upscaling)
- Compare multiple models on the same image side by side
- Compare model predictions against Ground Truth masks (for test images) with per-class IoU and F1 (Dice) metrics
- Upload your own image (JPG, PNG, GeoTIFF) with automatic resolution detection from GeoTIFF metadata
- Select an area directly on an interactive map of Poland and fetch a real-time orthophoto from the national Geoportal (GUGiK WMS)

## Segmentation Classes

| Class | Color |
|-------|-------|
| Background | ⬛ black |
| Buildings | 🟫 brown |
| Forest | 🟩 green |
| Water | 🟦 blue |
| Roads | ⬜ gray |

## Models

Six models are available — three architectures trained on each dataset:

### LandCover.ai (aerial, 25–50 cm/px)

| Model | Encoder | Window Size | Weights file |
|-------|---------|-------------|--------------|
| UNet | ResNet34 | 512 px | `landcover/unet_best.pth` |
| DeepLabV3+ | ResNet34 | 512 px | `landcover/deeplab_best.pth` |
| SegFormer | MiT-B2 | 512 px | `landcover/segformer_best.pth` |

### BigEarthNet / reBEN (Sentinel-2, 10 m/px)

| Model | Encoder | Window Size | Weights file |
|-------|---------|-------------|--------------|
| UNet | ResNet34 | 128 px | `bigearthnet/unet_best.pth` |
| DeepLabV3+ | ResNet34 | 128 px | `bigearthnet/deeplab_best.pth` |
| SegFormer | MiT-B2 | 128 px | `bigearthnet/segformer_best.pth` |

All CNN models (UNet, DeepLabV3+) use a ResNet34 encoder pretrained on ImageNet.
SegFormer uses its native hierarchical Mix Transformer encoder (MiT-B2).
Native reBEN patches (`120 × 120 px`) are temporarily reflect-padded to `128 × 128 px` during inference and cropped back to their original size.

## Application Structure

The app consists of a home page (`app.py`) and a single segmentation page
(`pages/segmentation.py`) with three tabs:

| Tab | Description |
|-----|-------------|
| **Sample images** | Choose from pre-loaded test tiles from LandCover.ai or reBEN; Ground Truth masks are available for per-class IoU and F1 evaluation |
| **Upload** | Upload your own image (JPG, PNG, TIF); resolution is detected automatically from GeoTIFF metadata or set manually |
| **Map** | Draw a rectangle on an interactive map of Poland; fetch an orthophoto from GUGiK Geoportal WMS; run segmentation on the downloaded image |

On all three tabs you can select one or more models and one or more target
resolutions — the app automatically switches between:
- **resolution comparison mode** (one model, multiple resolutions)
- **model comparison mode** (multiple models, one resolution)
- **single result mode** (one model, one resolution)

## Project Structure

```
seg-app/
├── app.py                      # Home page (Streamlit entry point)
├── pages/
│   └── segmentation.py         # Main segmentation page (hosts all three tabs)
├── components/
│   ├── sample_tab.py           # Tab: choose from test sample images
│   ├── upload_tab.py           # Tab: upload your own image
│   └── map_tab.py              # Tab: interactive map + Geoportal WMS
├── utils/
│   ├── config.py               # Classes, model paths, resolutions, sample image index
│   ├── display.py              # Streamlit rendering: masks, overlays, coverage tiles
│   ├── inference.py            # Tiled prediction with Gaussian blending
│   ├── models.py               # PyTorch model loading with st.cache_resource
│   └── session.py              # Shared session state helpers
├── models/
│   ├── weights.md              # Download instructions for pretrained model weights
│   ├── landcover/
│   │   ├── unet_best.pth
│   │   ├── deeplab_best.pth
│   │   └── segformer_best.pth
│   └── bigearthnet/
│       ├── unet_best.pth
│       ├── deeplab_best.pth
│       └── segformer_best.pth
├── assets/
│   └── samples/
│       ├── landcover/
│       │   ├── images/         # LandCover.ai test tiles (.jpg)
│       │   └── masks/          # Ground Truth masks (.png, pixel values 0–4)
│       └── bigearthnet/
│           ├── images/         # reBEN / BigEarthNet test tiles (.png)
│           └── masks/          # Ground Truth masks (.png, pixel values 0–4)
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation

### Requirements

- Python 3.10+
- pip

### Step 1 — Clone the repository

```bash
git clone https://github.com/anqa12/seg-app.git
cd seg-app
```

### Step 2 — Create a virtual environment and install dependencies

```bash
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

> The map tab requires `streamlit-folium` and `pyproj`. Both are included in `requirements.txt`.

### Step 3 — Download model weights

Unless model weights are stored directly in this repository due to file size,
see [`models/weights.md`](models/weights.md) for the download link and place the `.pth` files into the `models/` directory preserving the subdirectory structure:

```
models/landcover/unet_best.pth
models/landcover/deeplab_best.pth
models/landcover/segformer_best.pth
models/bigearthnet/unet_best.pth
models/bigearthnet/deeplab_best.pth
models/bigearthnet/segformer_best.pth
```

### Step 4 — Add sample images

```
assets/samples/landcover/images/    ← JPG tiles from LandCover.ai test split
assets/samples/landcover/masks/     ← PNG masks (pixel values 0–4)
assets/samples/bigearthnet/images/  ← PNG tiles exported from reBEN / BigEarthNet
assets/samples/bigearthnet/masks/   ← PNG masks (pixel values 0–4)
```

> BigEarthNet / reBEN images must be exported as **PNG** (not JPG) to preserve the
> exact pixel values after Sentinel-2 reflectance normalization
> (`clip(reflectance / 3000, 0, 1) * 255`).
> JPEG compression introduces artifacts that degrade model predictions.

### Step 5 — Run the app

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

## Technical Details

### Tiled Prediction with Gaussian Blending

For images larger than the model window (`512 × 512 px` for LandCover.ai,
`128 × 128 px` for reBEN), inference is performed using a sliding window with
50% overlap. Each window is weighted by a 2D Gaussian kernel so that central
pixels receive higher weight than edge pixels with truncated spatial context.
Softmax probability maps (not raw logits) are accumulated across overlapping
windows and the final class mask is obtained via `argmax`, eliminating visible
seam artifacts at tile boundaries.

### Edge Handling and Padding

All three architectures (ResNet34-based CNNs and MiT-B2 SegFormer) require
input dimensions divisible by 32 px. This constraint is satisfied automatically
by the fixed sliding-window size (`512` or `128 px`) without cropping the input
image:
- **Images larger than the window size:** the final window in each row and column is aligned flush with the image border (no artificial border margin is added).
- **Images smaller than the window size** (e.g., native `120 × 120 px` reBEN patches or heavily downsampled images): temporary **reflect padding** (`cv2.BORDER_REFLECT_101`, matching `PadIfNeeded` from training) is applied before inference and cropped back to the exact input dimensions afterward.

### Resolution Scaling

The scale factor is computed from the native resolution of the source image.
For GeoTIFF files, resolution is read from metadata (when a valid CRS and
non-identity geotransform are present); for other formats, the source
resolution is set manually (default: `25 cm/px`).

- Artificial upscaling above the native resolution is disabled in the app.
- Image downsampling uses area averaging (`cv2.INTER_AREA`) to prevent aliasing.
- When Ground Truth masks are available, the GT mask is never rescaled — predicted probability maps are resized back to the original mask grid with bilinear interpolation (`cv2.INTER_LINEAR`) before applying `argmax` and computing metrics.

### Geoportal WMS Integration

The map tab fetches real-time orthophotos from the Polish national Geoportal
(GUGiK) via OGC WMS. The bounding box drawn on the Leaflet/Folium map in
`EPSG:4326` (WGS 84) is transformed via `pyproj` into the Polish metric
coordinate system **`EPSG:2180`** (PUWG 1992). Image dimensions (`WIDTH`,
`HEIGHT`) are computed dynamically from the physical extent in meters and the
selected resolution (with a minimum extent of 50 m and a maximum request size
of 4096 px, corresponding to ~1024 m at 25 cm/px).

To ensure consistent coverage across both urban and rural areas of Poland, the
app queries the GUGiK orthophoto WMS services (`HighResolution` and
`StandardResolution` with automatic fallback when one service returns an empty
tile). Target resolution can also be adjusted manually to evaluate model
performance across different spatial scales.

### Normalization

| Dataset | Normalization at inference |
|---------|----------------------------|
| LandCover.ai & Geoportal (aerial, RGB uint8) | `pixel / 255.0` → `[0, 1]` |
| BigEarthNet / reBEN (exported as PNG uint8) | `pixel / 255.0` → `[0, 1]` — Sentinel-2 reflectance was pre-scaled via `clip(DN / 3000, 0, 1) * 255` at export time |

### Model Caching

All models are loaded once per session via `@st.cache_resource` — switching
between tabs or models does not trigger a reload.

## Author

Anna Grygar  
Engineering thesis — Informatics, Faculty of Applied Mathematics,  
Silesian University of Technology