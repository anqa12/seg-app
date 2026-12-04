import pytest
import torch
import torch.nn as nn
import numpy as np
from utils.inference import tile_layout, rescale, predict, check_rescale
from utils.config import NUM_CLASSES


# test model
class DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        # for obtaining the device (cuda or cpu)
        self.dummy_param = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        # x.shape = (Batch, Channels, Height, Width)
        B, _, H, W = x.shape
        return torch.randn(B, NUM_CLASSES, H, W).to(self.dummy_param.device)


# rescale preserves aspect ratio without rounding to multiples of 32
def test_rescale_preserves_aspect_ratio():
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    rescaled = rescale(img, scale=0.5)

    assert rescaled.shape == (50, 100, 3)


# cut the image with overlap = 0
def test_tile_layout_no_overlap():
    tile_size, ys, xs = tile_layout(H=128, W=128, tile_size=64, overlap=0.0)

    assert tile_size == 64
    assert ys == [0, 64]
    assert xs == [0, 64]


# cut the image with overlap = 0.5
def test_tile_layout_with_overlap():
    # img 100x100, tile 64, overlap 50%, stride 32
    # first: 0..64, second: 32..96, 4px are missing to 100, so it will be one more tile 36..100
    tile_size, ys, xs = tile_layout(H=100, W=100, tile_size=64, overlap=0.5)

    assert tile_size == 64
    assert ys == [0, 32, 36]
    assert xs == [0, 32, 36]


# img smaller than tile size -> single tile starting at (0, 0), padded in predict()
def test_tile_layout_image_smaller_than_tile():
    tile_size, ys, xs = tile_layout(H=50, W=50, tile_size=128, overlap=0.0)

    assert tile_size == 128
    assert ys == [0]
    assert xs == [0]


# do not allow upsample from lower res img to higher res img
def test_check_rescale_no_upsample():
    is_valid, reason = check_rescale((500, 500), 4.0)

    assert is_valid is False
    assert "powiększanie" in reason


# do not allow downscaling below MIN_SIDE_PX (32 px)
def test_check_rescale_too_small():
    is_valid, reason = check_rescale((100, 100), 0.2)  # -> 20x20 px

    assert is_valid is False
    assert "za małe" in reason


# test combining tiles back together without gaussian func
def test_predict_without_voting():
    model = DummyModel()
    img_np = np.zeros((100, 100, 3), dtype=np.uint8)

    result = predict(model, img_np, tile_size=64, overlap=0.0, use_voting=False)

    assert result is not None
    assert result.shape == (100, 100)
    assert result.dtype == np.uint8
    assert result.max() < NUM_CLASSES


# test combining tiles back together with tile overlap = 0.5 and gaussian voting
def test_predict_with_gaussian_voting():
    model = DummyModel()
    img_np = np.zeros((150, 150, 3), dtype=np.uint8)

    result = predict(model, img_np, tile_size=64, overlap=0.5, use_voting=True)

    assert result is not None
    assert result.shape == (150, 150)
    assert result.dtype == np.uint8


# test mirror padding + cropping back for an image smaller than tile_size
def test_predict_image_smaller_than_tile():
    model = DummyModel()
    img_np = np.zeros((50, 70, 3), dtype=np.uint8)

    result = predict(model, img_np, tile_size=128, overlap=0.5, use_voting=True)

    assert result is not None
    assert result.shape == (50, 70)
    assert result.dtype == np.uint8