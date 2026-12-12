"""
One-command OCT denoising smoke test.

Runs the project's optimized NLM, pretrained Noise2Noise (N2N), and
pretrained Noise2Void (N2V) denoisers on one B-scan, then saves/displays
a comparison image: four B-scan panels on top and, below them, the middle
A-scan intensity profile of each method on its own plot in a row.

Run from the repository root:
    python tests/test_denoising_pipeline.py

The U-Net architecture, tiled inference, checkpoint normalization, and NLM
parameters follow Mouse2_OCT_Denoiser_Evaluation.ipynb.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from skimage.restoration import denoise_nl_means


# ---------------------------------------------------------------------
# Project paths and parameters (defaults can be overridden at CLI)
# ---------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[1]

DDEFAULT_IMAGE = (
    REPO_ROOT
    / "tests"
    / "GOT1-4 NP_OD_Macula_3x0mm_600x100_XFAST_20261006T123029_OCT-1.tif"
)
DEFAULT_N2N_CHECKPOINT = (
    REPO_ROOT
    / "noise2noise"
    / "noise2noise_outputs"
    / "best_noise2noise_unet.pt"
)
DEFAULT_N2V_CHECKPOINT = (
    REPO_ROOT
    / "noise2void"
    / "noise2void_outputs"
    / "best_noise2void_unet.pt"
)
DEFAULT_OUTPUT = REPO_ROOT / "tests" / "denoising_smoke_test.png"

# Fixed parameters from the Mouse-1 NLM optimization/evaluation.
NLM_INTENSITY_RANGE = (0.050, 5.111)
NLM_H = 0.05
NLM_PATCH_SIZE = 5
NLM_PATCH_DISTANCE = 6
NLM_SIGMA = 0.0
NLM_FAST_MODE = True

# Same overlapping-tile inference settings as the evaluation notebook.
MODEL_TILE_SIZE = 128
MODEL_TILE_OVERLAP = 32
MODEL_BASE_CHANNELS_DEFAULT = 32


# ---------------------------------------------------------------------
# U-Net architecture copied from the evaluation notebook
# ---------------------------------------------------------------------

class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, groups: int = 8):
        super().__init__()
        group_count = min(groups, out_channels)
        while out_channels % group_count != 0:
            group_count -= 1

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(group_count, out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(group_count, out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class SmallUNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, base=32):
        super().__init__()
        self.enc1 = ConvBlock(in_channels, base)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(base, base * 2)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.pool3 = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(base * 4, base * 8)

        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = ConvBlock(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = ConvBlock(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = ConvBlock(base * 2, base)
        self.out_conv = nn.Conv2d(base, out_channels, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bottleneck(self.pool3(e3))

        d3 = self.up3(b)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return self.out_conv(d1)


# ---------------------------------------------------------------------
# Loading and validation
# ---------------------------------------------------------------------

def load_bscan(path: Path, uint8_range: tuple[float, float]) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"B-scan not found: {path}")

    with Image.open(path) as pil_image:
        pil_image = ImageOps.exif_transpose(pil_image)
        if pil_image.mode not in ("L", "I", "I;16", "F"):
            pil_image = pil_image.convert("L")
        raw = np.asarray(pil_image)

    if raw.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale B-scan; got shape {raw.shape}.")
    if not np.isfinite(raw).all():
        raise ValueError("Input B-scan contains NaN or infinite values.")

    # JPEG files are normally 8-bit. Map their display range to the
    # project's fixed OCT intensity scale before applying the notebook
    # normalization ranges. This is an intensity-scale conversion, not
    # a denoising operation.
    if raw.dtype == np.uint8:
        low, high = uint8_range
        if high <= low:
            raise ValueError("--uint8-range must have high > low.")
        image = raw.astype(np.float32) / 255.0
        image = image * (high - low) + low
        print(
            f"Input is uint8; mapped [0, 255] to [{low:.4f}, {high:.4f}]. "
            "Confirm this matches the scale used when the JPEG was exported."
        )
    else:
        image = raw.astype(np.float32)

    if min(image.shape) < 8:
        raise ValueError(f"Image is too small for the U-Net: {image.shape}")

    print(f"Loaded B-scan: {path}")
    print(f"Shape: {image.shape}; dtype on disk: {raw.dtype}")
    print(
        f"Working intensity range: {image.min():.5f} to {image.max():.5f}"
    )
    return image


def load_checkpoint(path: Path, method_name: str, device):
    if not path.exists():
        raise FileNotFoundError(
            f"{method_name} checkpoint not found:\n  {path}\n"
            "Train the model or pass the correct checkpoint path."
        )

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")

    if not isinstance(checkpoint, dict):
        raise TypeError(f"{method_name} checkpoint must be a dictionary.")

    config = checkpoint.get("config", {})
    if not isinstance(config, dict):
        config = {}

    state = None
    for key in ("model_state_dict", "state_dict", "model"):
        if key in checkpoint and isinstance(checkpoint[key], dict):
            state = checkpoint[key]
            break
    if state is None and checkpoint and all(
        torch.is_tensor(value) for value in checkpoint.values()
    ):
        state = checkpoint
    if state is None:
        raise KeyError(
            f"Could not find model_state_dict/state_dict in {method_name} checkpoint."
        )

    state = {
        key.replace("module.", "", 1) if key.startswith("module.") else key: value
        for key, value in state.items()
    }

    first_key = "enc1.block.0.weight"
    inferred_base = (
        int(state[first_key].shape[0])
        if first_key in state
        else MODEL_BASE_CHANNELS_DEFAULT
    )
    base_channels = int(config.get("base_channels", inferred_base))
    if base_channels != inferred_base:
        warnings.warn(
            f"{method_name}: checkpoint config and first convolution disagree; "
            f"using inferred base_channels={inferred_base}."
        )
        base_channels = inferred_base

    model = SmallUNet(base=base_channels).to(device)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            f"{method_name} checkpoint is not compatible with the SmallUNet "
            "architecture used in the project evaluation notebook. "
            "Check the corresponding training notebook/model definition."
        ) from exc
    model.eval()

    low = config.get("intensity_low", config.get("intensity_min"))
    high = config.get("intensity_high", config.get("intensity_max"))
    if low is None or high is None:
        raise ValueError(
            f"{method_name} checkpoint does not store intensity_low/high. "
            "The evaluation notebook requires the exact training normalization "
            "range; do not estimate a new range from this test image."
        )

    norm_range = (float(low), float(high))
    if not np.isfinite(norm_range).all() or norm_range[1] <= norm_range[0]:
        raise ValueError(f"Invalid {method_name} normalization range: {norm_range}")

    print(
        f"{method_name} checkpoint loaded "
        f"(epoch={checkpoint.get('epoch', 'not stored')}, "
        f"normalization={norm_range})."
    )
    return model, norm_range


# ---------------------------------------------------------------------
# Inference functions copied from the evaluation notebook
# ---------------------------------------------------------------------

def tile_starts(length: int, tile_size: int, stride: int) -> list[int]:
    if length <= tile_size:
        return [0]
    starts = list(range(0, length - tile_size + 1, stride))
    final_start = length - tile_size
    if starts[-1] != final_start:
        starts.append(final_start)
    return starts


def denoise_unet_tiled(
    image: np.ndarray,
    model: nn.Module,
    norm_range: tuple[float, float],
    device,
    tile_size: int = MODEL_TILE_SIZE,
    overlap: int = MODEL_TILE_OVERLAP,
) -> np.ndarray:
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 2:
        raise ValueError("Expected a 2D B-scan.")

    low, high = norm_range
    normalized = np.clip((image - low) / (high - low), 0.0, 1.0)

    height, width = normalized.shape
    pad_h = max(0, tile_size - height)
    pad_w = max(0, tile_size - width)
    if pad_h or pad_w:
        normalized_pad = np.pad(
            normalized,
            ((0, pad_h), (0, pad_w)),
            mode="reflect" if min(height, width) > 1 else "edge",
        )
    else:
        normalized_pad = normalized

    hp, wp = normalized_pad.shape
    stride = tile_size - overlap
    if stride <= 0:
        raise ValueError("Tile overlap must be smaller than tile size.")

    z_starts = tile_starts(hp, tile_size, stride)
    x_starts = tile_starts(wp, tile_size, stride)

    # Positive Hann weights prevent zero-weight tile edges.
    one_d = np.maximum(np.hanning(tile_size).astype(np.float32), 0.05)
    blend_weight = np.outer(one_d, one_d).astype(np.float32)

    accum = np.zeros((hp, wp), dtype=np.float32)
    weights = np.zeros((hp, wp), dtype=np.float32)

    model.eval()
    with torch.no_grad():
        for z0 in z_starts:
            for x0 in x_starts:
                tile = normalized_pad[
                    z0 : z0 + tile_size, x0 : x0 + tile_size
                ]
                tensor = torch.from_numpy(tile[None, None, ...]).to(device)
                prediction = (
                    model(tensor)
                    .squeeze()
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )
                prediction = np.clip(prediction, 0.0, 1.0)

                accum[
                    z0 : z0 + tile_size, x0 : x0 + tile_size
                ] += prediction * blend_weight
                weights[
                    z0 : z0 + tile_size, x0 : x0 + tile_size
                ] += blend_weight

    output_norm = accum / np.maximum(weights, 1e-8)
    output_norm = output_norm[:height, :width]
    output = output_norm * (high - low) + low
    return output.astype(np.float32)


def denoise_nlm(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image, dtype=np.float32)
    low, high = NLM_INTENSITY_RANGE
    normalized = (image - low) / (high - low)

    denoised_normalized = denoise_nl_means(
        normalized,
        h=NLM_H,
        patch_size=NLM_PATCH_SIZE,
        patch_distance=NLM_PATCH_DISTANCE,
        fast_mode=NLM_FAST_MODE,
        sigma=NLM_SIGMA,
        preserve_range=True,
        channel_axis=None,
    )
    return (
        denoised_normalized * (high - low) + low
    ).astype(np.float32)


# ---------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------

def make_comparison_figure(
    images: dict[str, np.ndarray],
    output_path: Path,
    display_limits: tuple[float, float],
):
    original = images["Noisy input"]
    x_mid = original.shape[1] // 2
    depth = np.arange(original.shape[0])
    n_panels = len(images)

    fig = plt.figure(figsize=(16, 9), constrained_layout=True)
    grid = fig.add_gridspec(2, n_panels, height_ratios=(1.0, 1.0))

    # Top row: B-scans.
    for col, (name, image) in enumerate(images.items()):
        ax = fig.add_subplot(grid[0, col])
        ax.imshow(
            image,
            cmap="gray",
            vmin=display_limits[0],
            vmax=display_limits[1],
            aspect="auto",
            interpolation="nearest",
        )
        ax.axvline(x_mid, color="red", linewidth=0.8, alpha=0.7)
        ax.set_title(name)
        ax.set_xlabel("Lateral (pixels)")
        if col == 0:
            ax.set_ylabel("Depth (pixels)")
        else:
            ax.set_yticklabels([])

    # Bottom row: one A-scan profile plot per method, side by side.
    # Axes are shared so the profiles are directly comparable.
    all_profiles = np.concatenate([img[:, x_mid] for img in images.values()])
    pad = 0.03 * (all_profiles.max() - all_profiles.min())
    x_limits = (all_profiles.min() - pad, all_profiles.max() + pad)

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    profile_axes = []
    for col, (name, image) in enumerate(images.items()):
        share = profile_axes[0] if profile_axes else None
        ax = fig.add_subplot(grid[1, col], sharex=share, sharey=share)
        profile_axes.append(ax)

        ax.plot(
            image[:, x_mid],
            depth,
            linewidth=1.1,
            color=colors[col % len(colors)],
        )
        ax.set_xlim(*x_limits)
        ax.set_ylim(original.shape[0] - 1, 0)
        ax.set_title(f"{name} A-scan (x = {x_mid})")
        ax.set_xlabel("Intensity")
        ax.grid(alpha=0.25)
        if col == 0:
            ax.set_ylabel("Depth (pixels)")
        else:
            ax.tick_params(labelleft=False)

    fig.suptitle("OCT denoising smoke test", fontsize=15)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=250, bbox_inches="tight")
    print(f"Saved comparison figure: {output_path}")
    plt.show()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run NLM, N2N, and N2V on one OCT B-scan."
    )
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--n2n-checkpoint", type=Path, default=DEFAULT_N2N_CHECKPOINT)
    parser.add_argument("--n2v-checkpoint", type=Path, default=DEFAULT_N2V_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--uint8-range",
        type=float,
        nargs=2,
        default=NLM_INTENSITY_RANGE,
        metavar=("LOW", "HIGH"),
        help=(
            "Intensity range assigned to uint8 JPEG values [0,255]. "
            "Default: 0.050 5.111 (project NLM range)."
        ),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    noisy = load_bscan(args.image, tuple(args.uint8_range))

    # NLM uses the fixed optimized parameters from the project notebook.
    print("Running NLM...")
    nlm = denoise_nlm(noisy)

    # CNNs use the exact normalization ranges stored in their checkpoints.
    n2n_model, n2n_range = load_checkpoint(
        args.n2n_checkpoint, "N2N", device
    )
    n2v_model, n2v_range = load_checkpoint(
        args.n2v_checkpoint, "N2V", device
    )

    print("Running Noise2Noise...")
    n2n = denoise_unet_tiled(noisy, n2n_model, n2n_range, device)

    print("Running Noise2Void...")
    n2v = denoise_unet_tiled(noisy, n2v_model, n2v_range, device)

    images = {
        "Noisy input": noisy,
        "NLM": nlm,
        "Noise2Noise": n2n,
        "Noise2Void": n2v,
    }

    for name, result in images.items():
        if result.shape != noisy.shape:
            raise RuntimeError(
                f"{name} output shape {result.shape} does not match input {noisy.shape}."
            )
        if not np.isfinite(result).all():
            raise RuntimeError(f"{name} output contains NaN or infinite values.")

    # Use the noisy input's display limits for every panel.
    vmin, vmax = np.percentile(noisy, [1, 99.5])
    if vmax <= vmin:
        raise ValueError("Input image has no usable display intensity range.")

    print("\nDenoising completed.")
    for name, result in images.items():
        print(
            f"{name:12s}: shape={result.shape}, "
            f"range=[{result.min():.5f}, {result.max():.5f}]"
        )

    make_comparison_figure(images, args.output, (float(vmin), float(vmax)))


if __name__ == "__main__":
    main()