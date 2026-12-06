# Pretrained Model Weights

Due to GitHub file size limits, trained PyTorch model checkpoints (`.pth`) are
hosted externally on the Silesian University of Technology cloud storage
(university drive).

## Download Link

- **University cloud folder:** `https://polslpl-my.sharepoint.com/:f:/g/personal/ag306550_student_polsl_pl/IgD8-sc80xPaSaqfQy4mNUh7AZPCacc3tggjM4OTVmgGhdY?e=FHryAJ`

## Included Checkpoints

Download all six `.pth` files and place them inside the `models/` directory
preserving the exact folder structure shown below.

### LandCover.ai (aerial imagery, 25–50 cm/px, window `512 × 512 px`)

| Architecture | Encoder | Target path |
|--------------|---------|-------------|
| U-Net | ResNet-34 | `models/landcover/unet_best.pth` |
| DeepLabV3+ | ResNet-34 | `models/landcover/deeplab_best.pth` |
| SegFormer | MiT-B2 | `models/landcover/segformer_best.pth` |

### reBEN / BigEarthNet (Sentinel-2, 10 m/px, window `128 × 128 px`)

| Architecture | Encoder | Target path |
|--------------|---------|-------------|
| U-Net | ResNet-34 | `models/bigearthnet/unet_best.pth` |
| DeepLabV3+ | ResNet-34 | `models/bigearthnet/deeplab_best.pth` |
| SegFormer | MiT-B2 | `models/bigearthnet/segformer_best.pth` |

## Expected Directory Structure

```text
seg-app/
└── models/
    ├── weights.md
    ├── landcover/
    │   ├── unet_best.pth
    │   ├── deeplab_best.pth
    │   └── segformer_best.pth
    └── bigearthnet/
        ├── unet_best.pth
        ├── deeplab_best.pth
        └── segformer_best.pth
```

## Notes

- All checkpoints store PyTorch `state_dict` weights for 5 semantic classes
  (`0: Background`, `1: Buildings`, `2: Forest`, `3: Water`, `4: Roads`).
- Models are instantiated via `segmentation_models_pytorch` and loaded
  automatically on CPU or CUDA GPU inside `utils/models.py`.