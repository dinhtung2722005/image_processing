"""Image-processing algorithms, independent of InsightFace and neural models.

Adapted from the InsightFace project (README declares the code MIT-licensed):
  utils/face_align.py: square_crop, transform
  model_zoo/inswapper.py: erode/dilate, Gaussian mask feathering, alpha blending
  app/privateframe/artifact_render.py: Gaussian blur and mosaic
Original InsightFace contributors include Jia Guo. See HUONG_DAN.txt for the
precise source mapping and the classroom additions (threshold, Canny, opening,
closing). This demo uses OpenCV directly and does not import insightface.
"""

from dataclasses import dataclass
from pathlib import Path
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class Parameters:
    size: int = 640
    angle: float = 20.0
    scale: float = 1.0
    kernel: int = 15
    sigma: float = 0.0
    block: int = 16
    threshold: int = 127
    invert: bool = False
    low: int = 60
    high: int = 140


# ROI uses image coordinates: x1/y1 inclusive, x2/y2 exclusive.
def region_bounds(image, roi=None):
    height, width = image.shape[:2]
    if roi is None:
        return 0, 0, width, height
    x1, y1, x2, y2 = map(int, roi)
    x1, x2 = sorted((min(width, max(0, x1)), min(width, max(0, x2))))
    y1, y2 = sorted((min(height, max(0, y1)), min(height, max(0, y2))))
    if x1 == x2 or y1 == y2:
        raise ValueError('Vùng chọn phải có chiều rộng và chiều cao lớn hơn 0.')
    return x1, y1, x2, y2


def odd_kernel(value):
    value = max(1, int(value))
    return value if value % 2 else value + 1


def grayscale(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()


def binary_mask(image, threshold=127, invert=False):
    method = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    return cv2.threshold(grayscale(image), int(threshold), 255, method)[1]


def square_resize(image, size):
    """Same top-left padding convention as face_align.square_crop()."""
    size = max(1, int(size))
    height, width = image.shape[:2]
    scale = size / max(height, width)
    new_width = max(1, min(size, int(width * scale)))
    new_height = max(1, min(size, int(height * scale)))
    resized = cv2.resize(image, (new_width, new_height))
    result = np.zeros((size, size, 3), dtype=np.uint8)
    result[:new_height, :new_width] = resized
    return result


def affine_transform(image, angle, scale):
    """Rotation/scaling around the center, retaining the input canvas size."""
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), angle, scale)
    return cv2.warpAffine(image, matrix, (width, height), borderValue=(0, 0, 0))


def mosaic(region, block):
    height, width = region.shape[:2]
    block = max(1, int(block))
    small = cv2.resize(region, (max(1, math.ceil(width / block)),
                               max(1, math.ceil(height / block))),
                       interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)


def apply_operation(image, operation, params=Parameters(), roi=None):
    if image is None or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError('Ảnh đầu vào phải là ảnh BGR 8-bit, 3 kênh.')
    x1, y1, x2, y2 = region_bounds(image, roi)
    kernel = odd_kernel(params.kernel)
    if operation == 'crop':
        return image[y1:y2, x1:x2].copy()
    if operation == 'resize':
        return square_resize(image, params.size)
    if operation == 'affine':
        return affine_transform(image, params.angle, params.scale)
    if operation in ('gaussian', 'mosaic', 'feather'):
        region = image[y1:y2, x1:x2]
        if operation == 'mosaic':
            changed = mosaic(region, params.block)
        else:
            changed = cv2.GaussianBlur(region, (kernel, kernel), params.sigma)
        if operation == 'feather':
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
            mask[y1:y2, x1:x2] = 255
            alpha = cv2.GaussianBlur(mask, (kernel, kernel), params.sigma).astype(np.float32) / 255
            blurred = cv2.GaussianBlur(image, (kernel, kernel), params.sigma)
            alpha = alpha[..., None]
            return np.clip(alpha * blurred + (1 - alpha) * image, 0, 255).round().astype(np.uint8)
        result = image.copy()
        result[y1:y2, x1:x2] = changed
        return result
    if operation == 'gray':
        return grayscale(image)
    if operation == 'canny':
        if params.low > params.high:
            raise ValueError('Ngưỡng Canny thấp phải nhỏ hơn hoặc bằng ngưỡng cao.')
        smoothed = cv2.GaussianBlur(grayscale(image), (kernel, kernel), params.sigma)
        return cv2.Canny(smoothed, params.low, params.high)
    mask = binary_mask(image, params.threshold, params.invert)
    if operation == 'threshold':
        return mask
    element = np.ones((kernel, kernel), dtype=np.uint8)
    if operation == 'erode':
        return cv2.erode(mask, element, iterations=1)
    if operation == 'dilate':
        return cv2.dilate(mask, element, iterations=1)
    if operation == 'opening':
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, element)
    if operation == 'closing':
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, element)
    raise ValueError(f'Phép xử lý không tồn tại: {operation}')


def read_image(path):
    # imdecode/fromfile supports Windows paths containing Vietnamese characters.
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Không đọc được ảnh. Hãy chọn ảnh PNG, JPEG, BMP hoặc WebP.')
    return image


def write_image(path, image):
    path = Path(path)
    extension = path.suffix.lower()
    if extension not in ('.png', '.jpg', '.jpeg', '.bmp', '.webp'):
        raise ValueError('Đuôi ảnh cần là .png, .jpg, .bmp hoặc .webp.')
    success, encoded = cv2.imencode(extension, image)
    if not success:
        raise ValueError('Không mã hóa được ảnh kết quả.')
    encoded.tofile(str(path))


def sample_image():
    """Deterministic, locally generated teaching image; no downloaded assets."""
    image = np.full((600, 900, 3), (33, 26, 20), dtype=np.uint8)
    cv2.rectangle(image, (55, 105), (325, 365), (225, 210, 55), -1)
    cv2.circle(image, (510, 235), 130, (65, 175, 245), -1)
    cv2.fillPoly(image, [np.array([[675, 365], [785, 105], [875, 365]])], (180, 100, 230))
    cv2.putText(image, 'IMAGE PROCESSING LAB', (50, 60), cv2.FONT_HERSHEY_SIMPLEX,
                1.1, (240, 240, 240), 2, cv2.LINE_AA)
    cv2.putText(image, 'Drag a region - change parameters - compare', (50, 560),
                cv2.FONT_HERSHEY_SIMPLEX, .65, (200, 200, 200), 1, cv2.LINE_AA)
    for index in range(11):
        x = 60 + index * 72
        cv2.rectangle(image, (x, 415), (x + 36, 495), (240, 240, 240), -1)
    # White speckles outside the shapes and black holes inside them demonstrate
    # opening/closing and erosion/dilation on thresholded images.
    rng = np.random.default_rng(24)
    for _ in range(85):
        x, y = int(rng.integers(45, 870)), int(rng.integers(95, 510))
        color = (0, 0, 0) if image[y, x].mean() > 110 else (255, 255, 255)
        cv2.circle(image, (x, y), 2, color, -1)
    return image


def comparison_image(original, result):
    canvas = np.full((620, 1500, 3), 245, dtype=np.uint8)
    for left, img, label in ((20, original, 'ORIGINAL'), (770, result, 'RESULT')):
        color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
        h, w = color.shape[:2]
        ratio = min(710 / w, 535 / h)
        width, height = max(1, round(w * ratio)), max(1, round(h * ratio))
        resized = cv2.resize(color, (width, height), interpolation=cv2.INTER_AREA)
        x = left + (710 - width) // 2
        y = 65 + (535 - height) // 2
        canvas[y:y + height, x:x + width] = resized
        cv2.putText(canvas, label, (left + 12, 42), cv2.FONT_HERSHEY_SIMPLEX,
                    .85, (65, 65, 65), 2, cv2.LINE_AA)
    return canvas
