
import numpy as np

from scipy.ndimage import gaussian_filter, shift
from skimage.registration import phase_cross_correlation


def register_bscans_gradient_magnitude(
    bscan_stack,
    reference_index=None,
    depth_range=(0, 500),
    sigma=1.5,
    upsample_factor=10,
):
    """
    Register a stack of OCT B-scans using gradient-magnitude features.

    Registration procedure:
        1. Select the middle B-scan as the default reference.
        2. Crop each B-scan to the specified depth range.
        3. Apply Gaussian smoothing.
        4. Calculate gradient magnitude using Sobel filters.
        5. Estimate translational shifts using phase cross-correlation.
        6. Apply the shifts to the original, unsmoothed B-scans.

    Parameters
    ----------
    bscan_stack : ndarray
        Input array with shape (n_frames, depth, lateral).

    reference_index : int or None, optional
        Index of the reference B-scan. If None, uses the middle
        frame (n_frames // 2).

    depth_range : tuple, optional
        (start, stop) depth range used to estimate registration shifts.
        Default is (0, 500).

    sigma : float or tuple, optional
        Gaussian smoothing sigma used before calculating gradients.
        Default is 1.5.

    upsample_factor : int, optional
        Subpixel precision for phase cross-correlation.
        Default is 10.

    Returns
    -------
    registered_stack : ndarray
        Registered B-scans with the same shape as the input.

    shifts : ndarray
        Estimated shifts with shape (n_frames, 2).
        Columns are (axial_shift, lateral_shift).
    """

    bscan_stack = np.asarray(bscan_stack)

    if bscan_stack.ndim != 3:
        raise ValueError(
            "bscan_stack must have shape (n_frames, depth, lateral)."
        )

    if not np.issubdtype(bscan_stack.dtype, np.number):
        raise TypeError("bscan_stack must contain numeric values.")

    if not np.all(np.isfinite(bscan_stack)):
        raise ValueError("bscan_stack contains NaN or infinite values.")

    n_frames, depth, lateral = bscan_stack.shape

    if n_frames == 0 or depth == 0 or lateral == 0:
        raise ValueError("bscan_stack dimensions must be nonzero.")

    if reference_index is None:
        reference_index = n_frames // 2

    if not 0 <= reference_index < n_frames:
        raise ValueError("reference_index is outside the stack.")

    start, stop = depth_range

    if not (0 <= start < stop <= depth):
        raise ValueError(
            "depth_range must satisfy 0 <= start < stop <= depth."
        )

    if upsample_factor < 1:
        raise ValueError("upsample_factor must be at least 1.")

    # Convert to floating point for registration and interpolation.
    stack = bscan_stack.astype(np.float32, copy=False)

    # --------------------------------------------------------
    # Feature extraction
    # --------------------------------------------------------

    def gradient_magnitude(image):
        smooth = gaussian_filter(image, sigma=sigma)

        gradient_lateral = np.gradient(smooth, axis=1)
        gradient_axial = np.gradient(smooth, axis=0)

        return np.hypot(gradient_lateral, gradient_axial)

    # Reference features
    reference_crop = stack[reference_index, start:stop, :]
    reference_gradient = gradient_magnitude(reference_crop)

    # --------------------------------------------------------
    # Estimate shifts and register original B-scans
    # --------------------------------------------------------

    registered_stack = np.empty(stack.shape, dtype=np.float32)
    shifts = np.zeros((n_frames, 2), dtype=np.float32)

    for i in range(n_frames):

        if i == reference_index:
            registered_stack[i] = stack[i]
            continue

        moving_crop = stack[i, start:stop, :]
        moving_gradient = gradient_magnitude(moving_crop)

        estimated_shift, _, _ = phase_cross_correlation(
            reference_gradient,
            moving_gradient,
            upsample_factor=upsample_factor,
        )

        shifts[i] = estimated_shift

        # Apply the estimated shift to the original B-scan.
        registered_stack[i] = shift(
            stack[i],
            shift=estimated_shift,
            order=1,
            mode="constant",
            cval=0,
            prefilter=False,
        )

    return registered_stack, shifts


def create_reference_image(
    registered_stack,
    shifts,
    n_frames=64,
    random_state=42,
    exclude_indices=None,
    frame_indices=None,
    depth_range=(0, 500),
):
    """
    Create an OCT reference image by averaging aligned B-scans.

    Frames are randomly selected without replacement unless
    frame_indices are explicitly supplied.

    Zero-filled borders introduced during registration are
    accounted for using validity masks derived from the shifts.

    Parameters
    ----------
    registered_stack : ndarray
        Registered B-scans with shape (n_frames, depth, lateral).

    shifts : ndarray
        Registration shifts with shape (n_frames, 2), as returned
        by register_bscans_gradient_magnitude().

    n_frames : int, optional
        Number of B-scans to average. Default is 64.

    random_state : int, optional
        Seed for reproducible random frame selection.

    exclude_indices : array-like or None, optional
        Frame indices that must not be selected. Useful for keeping
        reference frames separate from denoising evaluation frames.

    frame_indices : array-like or None, optional
        Explicit frame indices to average. If supplied, random
        selection is not performed.

    depth_range : tuple, optional
        (start, stop) depth range returned in the reference image.
        Default is (0, 500).

    Returns
    -------
    reference_image : ndarray
        Averaged reference image with shape (selected_depth, lateral).

    selected_indices : ndarray
        Original indices of the B-scans used to create the reference.
    """

    registered_stack = np.asarray(registered_stack)
    shifts = np.asarray(shifts)

    if registered_stack.ndim != 3:
        raise ValueError(
            "registered_stack must have shape (n_frames, depth, lateral)."
        )

    n_available, depth, lateral = registered_stack.shape

    if n_available == 0 or depth == 0 or lateral == 0:
        raise ValueError("registered_stack dimensions must be nonzero.")

    if not np.all(np.isfinite(registered_stack)):
        raise ValueError("registered_stack contains NaN or infinite values.")

    if shifts.shape != (n_available, 2):
        raise ValueError(
            "shifts must have shape (n_frames, 2), matching registered_stack."
        )

    if not np.all(np.isfinite(shifts)):
        raise ValueError("shifts contains NaN or infinite values.")

    start, stop = depth_range

    if not (0 <= start < stop <= depth):
        raise ValueError(
            "depth_range must satisfy 0 <= start < stop <= depth."
        )

    if not isinstance(n_frames, (int, np.integer)) or n_frames <= 0:
        raise ValueError("n_frames must be a positive integer.")

    # --------------------------------------------------------
    # Select reference frames
    # --------------------------------------------------------

    excluded = (
        np.array([], dtype=int)
        if exclude_indices is None
        else np.asarray(exclude_indices, dtype=int).ravel()
    )

    if np.any((excluded < 0) | (excluded >= n_available)):
        raise ValueError("exclude_indices contains invalid frame indices.")

    if frame_indices is None:

        available_indices = np.setdiff1d(
            np.arange(n_available),
            excluded,
        )

        if n_frames > len(available_indices):
            raise ValueError(
                "Not enough available frames for the requested average."
            )

        rng = np.random.default_rng(random_state)

        selected_indices = rng.choice(
            available_indices,
            size=n_frames,
            replace=False,
        )

    else:

        selected_indices = np.asarray(
            frame_indices,
            dtype=int
        ).ravel()

        if len(selected_indices) != n_frames:
            raise ValueError(
                "frame_indices must contain exactly n_frames indices."
            )

        if len(np.unique(selected_indices)) != len(selected_indices):
            raise ValueError("frame_indices contains duplicate indices.")

        if np.any(
            (selected_indices < 0) |
            (selected_indices >= n_available)
        ):
            raise ValueError("frame_indices contains invalid indices.")

        if np.intersect1d(selected_indices, excluded).size > 0:
            raise ValueError(
                "frame_indices contains an excluded frame."
            )

    # --------------------------------------------------------
    # Average while accounting for zero-filled borders
    # --------------------------------------------------------

    image_sum = np.zeros(
        (stop - start, lateral),
        dtype=np.float64,
    )

    weight_sum = np.zeros_like(image_sum)

    valid_template = np.ones(
        (depth, lateral),
        dtype=np.float32,
    )

    for idx in selected_indices:

        # Registered B-scan
        image = registered_stack[idx].astype(
            np.float32,
            copy=False,
        )

        # Reconstruct the valid-pixel mask using the same
        # translation applied during registration.
        valid_mask = shift(
            valid_template,
            shift=shifts[idx],
            order=1,
            mode="constant",
            cval=0,
            prefilter=False,
        )

        image_sum += image[start:stop, :]
        weight_sum += valid_mask[start:stop, :]

    reference_image = np.divide(
        image_sum,
        weight_sum,
        out=np.zeros_like(image_sum),
        where=weight_sum > 0,
    )

    return reference_image.astype(np.float32), selected_indices



from skimage.restoration import denoise_nl_means



def denoise_oct_nlm(
    bscan,
    intensity_range,
    h=0.05,
    patch_size=5,
    patch_distance=6,
    fast_mode=True,
    sigma=0.0,
):
    """
    Denoise a single 2D OCT B-scan using Non-Local Means.

    All images must use the same intensity_range to ensure
    consistent filtering strength across the dataset.

    Parameters
    ----------
    bscan : ndarray
        Input 2D grayscale OCT B-scan.

    intensity_range : tuple
        Fixed (minimum, maximum) intensity values shared
        across the dataset.

    h : float
        NLM filtering strength, relative to normalized intensity.

    patch_size : int
        Side length of comparison patches.

    patch_distance : int
        Search radius in pixels.

    fast_mode : bool
        Use fast NLM implementation.

    sigma : float
        Assumed additive Gaussian noise standard deviation
        in normalized intensity units.

    Returns
    -------
    denoised_bscan : ndarray
        Denoised image in the original intensity scale.
    """

    from skimage.restoration import denoise_nl_means

    bscan = np.asarray(bscan, dtype=np.float32)

    if bscan.ndim != 2:
        raise ValueError("bscan must be a 2D image.")

    if not np.all(np.isfinite(bscan)):
        raise ValueError("bscan contains NaN or infinite values.")

    intensity_min, intensity_max = intensity_range

    if intensity_max <= intensity_min:
        raise ValueError("Invalid intensity_range.")

    if h <= 0 or patch_size < 1 or patch_distance < 1:
        raise ValueError("Invalid NLM parameters.")

    if sigma < 0:
        raise ValueError("sigma cannot be negative.")

    # Normalize using the fixed dataset-wide intensity range
    intensity_span = intensity_max - intensity_min

    normalized = (
        bscan - intensity_min
    ) / intensity_span

    # Apply NLM
    denoised_normalized = denoise_nl_means(
        normalized,
        h=h,
        patch_size=patch_size,
        patch_distance=patch_distance,
        fast_mode=fast_mode,
        sigma=sigma,
        preserve_range=True,
        channel_axis=None,
    )

    # Restore original intensity scale
    denoised_bscan = (
        denoised_normalized * intensity_span
        + intensity_min
    )

    return denoised_bscan.astype(np.float32)


from pathlib import Path
import numpy as np


def create_train_val_split(
    bscan_stack,
    train_fraction=0.80,
    random_state=42,
    save_path="train_val_split.npz"
):
    """
    Randomly split a B-scan stack into training and validation sets.

    Parameters
    ----------
    bscan_stack : ndarray
        Original B-scan stack (n_frames, depth, lateral).

    train_fraction : float
        Fraction assigned to training. Default = 0.80.

    random_state : int
        Random seed for reproducibility.

    save_path : str or Path
        Location to save the split indices.

    Returns
    -------
    train_indices : ndarray
        Original indices assigned to training.

    val_indices : ndarray
        Original indices assigned to validation.
    """

    bscan_stack = np.asarray(bscan_stack)

    if bscan_stack.ndim != 3:
        raise ValueError(
            "Expected stack with shape (n_frames, depth, lateral)."
        )

    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1.")

    n_frames = bscan_stack.shape[0]

    # Randomly shuffle all frame indices
    rng = np.random.default_rng(random_state)
    shuffled_indices = rng.permutation(n_frames)

    # Determine split sizes
    n_train = int(n_frames * train_fraction)

    train_indices = np.sort(shuffled_indices[:n_train])
    val_indices = np.sort(shuffled_indices[n_train:])

    # Save indices and split information
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        save_path,
        train_indices=train_indices,
        val_indices=val_indices,
        n_frames=n_frames,
        train_fraction=train_fraction,
        random_state=random_state
    )

    # Report results
    print("Train/Validation Split Complete")
    print("--------------------------------")
    print(f"Total B-scans:      {n_frames}")
    print(f"Training B-scans:   {len(train_indices)} "
          f"({len(train_indices)/n_frames*100:.1f}%)")
    print(f"Validation B-scans: {len(val_indices)} "
          f"({len(val_indices)/n_frames*100:.1f}%)")
    print(f"Saved indices to:   {save_path}")

    return train_indices, val_indices
