import cv2
import numpy as np


def project_box(box, matrix, width, height, margin=0):
    x0, y0, x1, y1 = box
    points = np.float64([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]])
    projected = cv2.perspectiveTransform(points, matrix)[0]
    left, top = projected.min(axis=0) - margin
    right, bottom = projected.max(axis=0) + margin
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("Augmentation would clip an annotated field")
    return [float(v) for v in (left, top, right, bottom)]


def augment(image, fields, rng):
    height, width = image.shape[:2]
    angle, scale = rng.uniform(-1.6, 1.6), rng.uniform(0.98, 1.02)
    dx, dy = rng.uniform(-10, 10), rng.uniform(-9, 9)
    affine = cv2.getRotationMatrix2D((width/2, height/2), angle, scale)
    affine[:, 2] += (dx, dy)
    matrix = np.vstack((affine, (rng.uniform(-1e-6, 1e-6), rng.uniform(-1e-6, 1e-6), 1)))
    annotations = [{**f, "bbox_xyxy": project_box(f["bbox_xyxy"], matrix, width, height, margin=2)}
                   for f in fields]
    warped = cv2.warpPerspective(image, matrix, (width, height),
                                 flags=cv2.INTER_LINEAR, borderValue=(251, 251, 249))
    brightness, contrast = rng.uniform(-4, 4), rng.uniform(0.92, 1.08)
    blur = rng.uniform(0, 0.65)
    noise = rng.uniform(0.5, 2.0)
    noise_seed = rng.randrange(2**32)
    if blur >= 0.25:
        warped = cv2.GaussianBlur(warped, (3, 3), blur)
    array = (warped.astype(np.float32) - 128) * contrast + 128 + brightness
    array += np.random.default_rng(noise_seed).normal(0, noise, (height, width, 1)).astype(np.float32)
    params = {"homography": matrix.tolist(), "angle_degrees": angle, "scale": scale,
              "translation_px": [dx, dy], "brightness": brightness, "contrast": contrast,
              "blur_sigma": blur if blur >= 0.25 else 0, "noise_sigma": noise, "noise_seed": noise_seed}
    return np.clip(array, 0, 255).astype(np.uint8), annotations, params
