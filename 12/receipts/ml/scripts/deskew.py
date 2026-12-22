"""Use Vision's directed text edges to orient both recognizers in pixel space."""
import cv2
import numpy as np


def orient(image, vision):
    h, w = image.shape[:2]
    if len(vision['rec_polys']) < 4:
        return image, vision, 0
    points = np.asarray(vision['rec_polys'], dtype=float) * [w / 2000, h / 2000]
    edges = points[:, 1] - points[:, 0]
    angles = np.arctan2(edges[:, 1], edges[:, 0])
    direction = np.mean(np.exp(1j * angles))
    if abs(direction) < .65:
        return image, vision, 0
    center = np.angle(direction)
    angle = np.degrees(center + np.median(np.angle(np.exp(1j * (angles - center)))))
    if abs(angle) < 8:
        return image, vision, 0
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), float(angle), 1)
    width, height = np.ceil(abs(matrix[:, :2]) @ [w, h]).astype(int)
    matrix[:, 2] += [(width-w)/2, (height-h)/2]
    upright = cv2.warpAffine(image, matrix, (int(width), int(height)), borderValue=(255,255,255))
    rotated = points @ matrix[:, :2].T + matrix[:, 2]
    boxes = np.concatenate([rotated.min(axis=1), rotated.max(axis=1)], axis=1)
    return upright, dict(vision, rec_polys=rotated.tolist(), rec_boxes=boxes.tolist()), float(angle)
