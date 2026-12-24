from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont


SIZE = (1400, 980)
FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
FIELD_LABELS = {
    "doc_date": "Дата путевого листа",
    "vehicle_model": "Марка и модель автомобиля",
    "vehicle_plate": "Государственный регистрационный номер",
    "odometer_start": "Показания одометра при выезде",
    "odometer_end": "Показания одометра при возвращении",
    "distance_km": "Пробег, км",
    "departure_time": "Время выезда",
    "return_time": "Время возвращения",
    "working_hours": "Часы работы",
    "driver_name": "Фамилия, имя, отчество водителя",
}

# Regions are layout slots. Filled annotations are computed from the actual ink.
LAYOUTS = {
    "front": {
        "doc_date": (760, 155, 1290, 232),
        "vehicle_model": (115, 283, 640, 366), "vehicle_plate": (760, 283, 1290, 366),
        "driver_name": (115, 399, 1290, 481),
        "departure_time": (115, 570, 640, 651), "return_time": (760, 570, 1290, 651),
        "odometer_start": (115, 681, 640, 762), "odometer_end": (760, 681, 1290, 762),
    },
    "back": {"working_hours": (115, 661, 640, 748), "distance_km": (760, 661, 1290, 748)},
}


def font(name, size):
    return ImageFont.truetype(str(FONT_DIR / name), size)


def render_page(values, page_type, ids, rng):
    background = rng.randint(247, 254)
    image = Image.new("RGB", SIZE, (background, background, max(0, background-2)))
    draw = ImageDraw.Draw(image)
    regular = font("DejaVuSans.ttf", 20)
    heading = font("DejaVuSans-Bold.ttf", 32)
    draw.rectangle((79, 56, 1320, 915), outline="#8b9096", width=2)
    draw.text((112, 82), "ПУТЕВОЙ ЛИСТ" if page_type == "front" else "УЧЁТ РАБОТЫ АВТОМОБИЛЯ",
              fill="#202830", font=heading)
    draw.text((112, 864), "УЧЕБНЫЙ БЛАНК · ИСКУССТВЕННЫЕ ДАННЫЕ", font=regular, fill="#666f76")
    if page_type == "back":
        draw.text((116, 165), "Сведения о работе", font=regular, fill="#303941")
        for x in (115, 396, 692, 992, 1290):
            draw.line((x, 208, x, 578), fill="#a2aab0", width=2)
        for y in range(208, 579, 74):
            draw.line((115, y, 1290, y), fill="#a2aab0", width=2)
    fields = []
    for name, (left, top, right, bottom) in LAYOUTS[page_type].items():
        draw.rectangle((left, top, right, bottom), outline="#89949b", width=2)
        draw.text((left+12, top+5), FIELD_LABELS[name], font=regular, fill="#303941")
        text = values[name]
        if text is None:
            bbox = [left+10, top+31, right-10, bottom-7]
            state, kind = "empty", "not_applicable"
        else:
            kind = "printed" if rng.random() < 0.18 else "handwritten"
            style = "DejaVuSans.ttf" if kind == "printed" else "DejaVuSans-Oblique.ttf"
            value_font = font(style, rng.randint(30, 34))
            mask = Image.new("L", (right-left, bottom-top))
            mask_draw = ImageDraw.Draw(mask)
            x, y = 12+rng.randrange(8), 32+rng.randrange(3)
            measured = mask_draw.textbbox((x, y), text, font=value_font, anchor="lt")
            if not (0 <= measured[0] < measured[2] <= mask.width
                    and 0 <= measured[1] < measured[3] <= mask.height):
                raise ValueError("Value does not fit its layout slot")
            mask_draw.text((x, y), text, font=value_font, fill=255, anchor="lt")
            l, t, r, b = mask.getbbox()
            bbox = [left+l-3, top+t-3, left+r+3, top+b+3]
            ink = "#222831" if kind == "printed" else "#173b78"
            image.paste(ink, (left, top, right, bottom), mask)
            state = "filled"
        fields.append({"class_id": ids[name], "class_name": name, "bbox_xyxy": bbox, "state": state,
                       "text_type": kind, "transcription": text})
    return np.array(image), fields
