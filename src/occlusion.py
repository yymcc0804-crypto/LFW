"""Align detected faces and measure mask coverage on the visible face polygon."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


class LandmarkDetector:
    def __init__(self, weights):
        if not Path(weights).is_file():
            raise FileNotFoundError(f"68-point predictor not found: {weights}")
        import dlib
        self.detect = dlib.get_frontal_face_detector()
        self.predict = dlib.shape_predictor(str(weights))

    def __call__(self, image):
        gray = np.asarray(image.convert("L"))
        faces = self.detect(gray, 1)
        if len(faces) != 1:
            raise ValueError(f"Expected exactly one detected face, found {len(faces)}")
        shape = self.predict(gray, faces[0])
        if shape.num_parts != 68:
            raise ValueError(f"Expected 68 landmarks, found {shape.num_parts}")
        return np.array([(part.x, part.y) for part in shape.parts()], dtype=float)


def align(image, points, size=112):
    left, right = points[36:42].mean(0), points[42:48].mean(0)
    dx, dy = right - left
    distance = np.hypot(dx, dy)
    if distance < 2:
        raise ValueError("Degenerate eye landmarks")
    scale = .34 * size / distance
    linear = scale / distance * np.array([[dx, dy], [-dy, dx]])
    shift = np.array([.5, .37]) * size - linear @ ((left + right) / 2)
    inverse = np.linalg.inv(linear)
    coefficients = np.column_stack((inverse, -inverse @ shift)).ravel()
    aligned = image.transform((size, size), Image.Transform.AFFINE, coefficients, Image.Resampling.BILINEAR)
    valid = Image.new("L", image.size, 255).transform(
        (size, size), Image.Transform.AFFINE, coefficients, Image.Resampling.NEAREST)
    aligned.info["valid_face_pixels"] = np.asarray(valid) > 0
    return aligned, points @ linear.T + shift


def face_region(points, size):
    jaw = points[:17]
    brow = points[17:27].copy()
    brow[:, 1] -= .55 * (points[30, 1] - brow[:, 1]).mean()
    canvas = Image.new("L", size)
    ImageDraw.Draw(canvas).polygon([tuple(point) for point in np.vstack((jaw, brow[::-1]))], fill=255)
    return np.asarray(canvas) > 0


def make_template(mask_type, size=128):
    palette = {"surgical": (117, 184, 202), "n95": (226, 223, 210), "cloth": (66, 80, 109)}
    red, green, blue = palette[mask_type]
    yy, xx = np.indices((size, size), dtype=float) / (size - 1)
    if mask_type == "surgical":
        texture = 6 * np.cos(yy * np.pi * 10)
    elif mask_type == "n95":
        texture = 12 - 25 * np.abs(xx - .5)
    else:
        texture = 3 * np.sin(xx * 340) * np.sin(yy * 360)
    rgb = np.clip(np.stack([channel + texture for channel in (red, green, blue)], -1), 0, 255)
    return Image.fromarray(rgb.astype(np.uint8))


def perspective_coefficients(destination, source):
    equations, targets = [], []
    for (x, y), (u, v) in zip(destination, source, strict=True):
        equations.extend(((x, y, 1, 0, 0, 0, -u*x, -u*y),
                          (0, 0, 0, x, y, 1, -v*x, -v*y)))
        targets.extend((u, v))
    return np.linalg.solve(equations, targets)


def synthesize(image, points, ratio, mask_type, tolerance=.03):
    if not 0 <= ratio <= 1:
        raise ValueError("Coverage must be between zero and one")
    if ratio == 0:
        return image.copy(), 0.0, True
    region = face_region(points, image.size)
    support = image.info.get("valid_face_pixels")
    if support is not None:
        region &= support
    if not region.any():
        raise ValueError("Face region has no visible pixels")
    # Grow coverage from the chin upward. The high-coverage conditions can extend above the nose.
    yy, xx = np.indices(region.shape)
    nose = points[27]
    edge = yy + .10 * np.abs(xx - nose[0])
    occupied = np.sort(edge[region])
    top = occupied[max(0, round((1 - ratio) * len(occupied)) - 1)]
    covered = region & (edge > top)

    height, width = region.shape
    template = make_template(mask_type)
    destination = [(0, 0), (width-1, 0), (width-1, height-1), (0, height-1)]
    source = [(8, 8), (119, 12), (115, 119), (12, 115)]
    # Use the eye-line slope to tilt the template within the face contour.
    tilt = float(np.clip(points[45, 1] - points[36, 1], -6, 6))
    source = [(x, y + (tilt if i in (1, 2) else 0)) for i, (x, y) in enumerate(source)]
    warped = template.transform(image.size, Image.Transform.PERSPECTIVE,
                                perspective_coefficients(destination, source), Image.Resampling.BILINEAR)
    hard_alpha = Image.fromarray(covered.astype(np.uint8) * 255)
    feathered = np.asarray(hard_alpha.filter(ImageFilter.GaussianBlur(.65)))
    alpha_pixels = np.where(covered, np.maximum(feathered, 1), 0).astype(np.uint8)
    actual = float(np.count_nonzero(alpha_pixels) / region.sum())
    alpha = Image.fromarray(alpha_pixels)
    return Image.composite(warped, image, alpha), actual, abs(actual - ratio) <= tolerance
