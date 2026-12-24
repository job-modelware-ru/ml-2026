import math

from training.annotation.workflow import WorkflowError


_PIXEL_TOLERANCE = 1e-8


def rectangle_corners(result, image_width, image_height):
    """Return Label Studio rectangle vertices in original image pixels."""
    if (result.get("original_width"), result.get("original_height")) != (image_width, image_height):
        raise WorkflowError("Rectangle dimensions do not match the original image")
    if result.get("image_rotation", 0):
        raise WorkflowError("Image rotation requires a separate coordinate transform")
    value = result["value"]
    values = [value.get(key, 0 if key == "rotation" else None)
              for key in ("x", "y", "width", "height", "rotation")]
    if any(type(number) not in (int, float) or not math.isfinite(number) for number in values):
        raise WorkflowError("Invalid rectangle coordinates")
    x, y, width, height, angle = values
    if min(width, height, image_width, image_height) <= 0:
        raise WorkflowError("Rectangle and image dimensions must be positive")
    x, width = x * image_width / 100, width * image_width / 100
    y, height = y * image_height / 100, height * image_height / 100
    cosine, sine = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    # Exported x and y locate the top-left anchor. Image y increases downwards.
    return tuple((x + u * cosine - v * sine, y + u * sine + v * cosine)
                 for u, v in ((0, 0), (width, 0), (width, height), (0, height)))


def axis_aligned_rectangle(result, image_width, image_height):
    """Copy a result with its rotated geometry replaced by its enclosing AABB."""
    corners = rectangle_corners(result, image_width, image_height)
    xs, ys = zip(*corners)
    left, top, right, bottom = min(xs), min(ys), max(xs), max(ys)
    if (min(left, top) < -_PIXEL_TOLERANCE or right > image_width + _PIXEL_TOLERANCE
            or bottom > image_height + _PIXEL_TOLERANCE):
        raise WorkflowError("Rotated rectangle extends beyond the original image")
    value = result["value"]
    if value.get("rotation", 0) == 0:
        return result.copy()
    left, top = max(0, left), max(0, top)
    right, bottom = min(image_width, right), min(image_height, bottom)
    return {**result, "value": {
        **value,
        "x": left * 100 / image_width,
        "y": top * 100 / image_height,
        "width": (right - left) * 100 / image_width,
        "height": (bottom - top) * 100 / image_height,
        "rotation": 0,
    }}
