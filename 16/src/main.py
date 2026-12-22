"""Графический интерфейс для распознавания нарисованных символов."""

import io
import time
import tkinter as tk
from tkinter import font as tkfont

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps, ImageTk

from model_cli import CLASSES, build_parser, load_selected_model

args = build_parser("Форма распознавания символов").parse_args()
model = load_selected_model(args)
model_name = args.model

WINDOW_WIDTH = 600
WINDOW_HEIGHT = 600
PREVIEW_SIZE = 140
SYMBOL_COLOR = "black"
BACKGROUND = "white"

draw_color = "black"
brush_radius = 25
runtime_recognition = False
runtime_recognition_period = 0
saliency_timing_printed = False

preview_photo = None
heatmap_photo = None
class_buttons = []
last_pil_gray = None
top3_idx = None


def draw(event):
    """Рисует мазок кисти и при включённом режиме запускает распознавание."""
    global runtime_recognition_period
    x, y = event.x, event.y
    my_canvas.create_oval(
        x - brush_radius,
        y - brush_radius,
        x + brush_radius,
        y + brush_radius,
        fill=draw_color,
        outline=draw_color,
    )
    if runtime_recognition and draw_color == SYMBOL_COLOR:
        runtime_recognition_period += 1
        if runtime_recognition_period % 50 == 0:
            recognize_image(rebuild_buttons=False)
        if runtime_recognition_period > 1000:
            runtime_recognition_period = 0


def change_draw_color():
    """Переключает цвет кисти между цветом символа и фона."""
    global draw_color
    draw_color = BACKGROUND if draw_color == SYMBOL_COLOR else SYMBOL_COLOR


def make_change_color(event):
    change_draw_color()


def increase_draw_radius(event=None):
    global brush_radius
    brush_radius += 5


def decrease_draw_radius(event=None):
    global brush_radius
    if brush_radius > 5:
        brush_radius -= 5


def make_clear():
    """Очищает холст и сбрасывает результаты распознавания."""
    global last_pil_gray, top3_idx
    my_canvas.delete("all")
    label_model_recognition.config(text="No results for now")
    for button in class_buttons:
        button.destroy()
    class_buttons.clear()
    last_pil_gray = None
    top3_idx = None
    show_preview(Image.new("L", (28, 28), 0))
    show_heatmap(Image.new("RGB", (28, 28), (0, 0, 0)))


def toggle_runtime_recognition(event=None):
    global runtime_recognition
    runtime_recognition = not runtime_recognition
    label_runtime_recognition_status.config(
        text=f"Runtime recognition: {runtime_recognition}"
    )


def preprocess_image(canvas_image):
    """Готовит изображение с холста к подаче в нейросеть.

    Args:
        canvas_image: бинарный поток с PostScript-снимком холста.

    Returns:
        Изображение PIL в градациях серого размером 28x28.
    """
    pil_image = Image.open(canvas_image)
    pil_image = ImageOps.grayscale(pil_image)
    pil_image = ImageOps.invert(pil_image)

    bbox = pil_image.getbbox()
    if bbox:
        pil_image = pil_image.crop(bbox)
        max_side = max(pil_image.size)
        padded = Image.new("L", (int(max_side * 1.4), int(max_side * 1.4)), 0)
        offset = (
            (padded.width - pil_image.width) // 2,
            (padded.height - pil_image.height) // 2,
        )
        padded.paste(pil_image, offset)
        pil_image = padded

    return pil_image.resize((28, 28), Image.Resampling.LANCZOS)


def show_preview(pil_image):
    global preview_photo
    preview = pil_image.resize(
        (PREVIEW_SIZE, PREVIEW_SIZE), Image.Resampling.NEAREST
    )
    preview_photo = ImageTk.PhotoImage(preview)
    preview_label.config(image=preview_photo)


def show_heatmap(pil_rgb):
    global heatmap_photo
    heatmap = pil_rgb.resize(
        (PREVIEW_SIZE, PREVIEW_SIZE), Image.Resampling.NEAREST
    )
    heatmap_photo = ImageTk.PhotoImage(heatmap)
    heatmap_label.config(image=heatmap_photo)


def compute_saliency(input_tensor, class_idx):
    """Считает знаковый градиент выхода класса по входному изображению.

    Args:
        input_tensor: массив (1, 28, 28, 1) float32 со значениями в [0, 1].
        class_idx: индекс класса в CLASSES.

    Returns:
        Массив (28, 28) в диапазоне [-1, 1]. Положительные значения
        указывают пиксели, усиливающие класс, отрицательные — ослабляющие.
    """
    global saliency_timing_printed
    start_time = time.perf_counter()
    img_var = tf.Variable(input_tensor, dtype=tf.float32)
    with tf.GradientTape() as tape:
        preds = model(img_var, training=False)
        target_score = preds[0, class_idx]
    grads = tape.gradient(target_score, img_var)[0].numpy().squeeze()
    elapsed_ms = (time.perf_counter() - start_time) * 1000
    if not saliency_timing_printed:
        saliency_timing_printed = True
        print(
            f"Saliency для '{CLASSES[class_idx]}' посчитана за "
            f"{elapsed_ms:.2f} мс"
        )

    grads = grads.astype("float32")
    scale = float(np.abs(grads).max())
    if scale > 0:
        grads = grads / scale
    return grads


def overlay_saliency(pil_gray, signed_grads, alpha=0.75, top_k_frac=0.10):
    """Накладывает градиент на изображение: зелёный — добавить, красный — стереть."""
    base = np.array(pil_gray, dtype="float32") / 255.0
    grads = np.clip(np.array(signed_grads, dtype="float32"), -1, 1)
    on_stroke = base > 0.05
    off_stroke = ~on_stroke
    rgb = np.zeros((28, 28, 3), dtype="float32")

    if off_stroke.any():
        g_off = grads.copy()
        g_off[~off_stroke] = -np.inf
        k_add = max(1, int(off_stroke.sum() * top_k_frac))
        flat = np.argsort(g_off.ravel())[::-1][:k_add]
        for fi in flat:
            if g_off.ravel()[fi] > 0:
                r, c = divmod(int(fi), 28)
                rgb[r, c] = [0, 1, 0]

    if on_stroke.any():
        g_on = grads.copy()
        g_on[~on_stroke] = np.inf
        k_del = max(1, int(on_stroke.sum() * top_k_frac))
        flat = np.argsort(g_on.ravel())[:k_del]
        for fi in flat:
            if g_on.ravel()[fi] < 0:
                r, c = divmod(int(fi), 28)
                rgb[r, c] = [1, 0, 0]

    keep = on_stroke & (rgb.sum(axis=-1) == 0)
    v = base[keep] * 0.5
    rgb[keep] = np.stack([v, v, v], axis=-1)
    return Image.fromarray(
        (np.clip(rgb, 0, 1) * 255).astype("uint8"), mode="RGB"
    )


def show_saliency_for_class(class_idx, pil_gray_28):
    if pil_gray_28 is None:
        return
    img_array = np.array(pil_gray_28, dtype="float32") / 255.0
    input_tensor = img_array.reshape(1, 28, 28, 1)
    saliency = compute_saliency(input_tensor, class_idx)
    show_heatmap(overlay_saliency(pil_gray_28, saliency))


def recognize_image(rebuild_buttons=True):
    """Распознаёт символ на холсте и показывает топ-3 классов."""
    global last_pil_gray, top3_idx
    canvas_image = my_canvas.postscript(colormode="color")
    frame = preprocess_image(io.BytesIO(canvas_image.encode("utf-8")))
    last_pil_gray = frame
    show_preview(frame)
    img_array = np.array(frame, dtype="float32") / 255.0
    input_tensor = img_array.reshape(1, 28, 28, 1)

    prediction = model.predict(input_tensor, verbose=0)[0]

    top3_idx = np.argsort(prediction)[::-1][:3]
    top3_text = " | ".join(
        f"'{CLASSES[i]}' ({prediction[i] * 100:.1f}%)" for i in top3_idx
    )

    print(f"Top 3: {top3_text}")
    label_model_recognition.config(text=f"Результат: {top3_text}")

    show_heatmap(Image.new("RGB", (28, 28), (0, 0, 0)))

    if rebuild_buttons:
        for button in class_buttons:
            button.destroy()
        class_buttons.clear()
        for i in top3_idx:
            idx = int(i)
            button = tk.Button(
                classes_frame,
                text=f"'{CLASSES[idx]}' ({prediction[idx] * 100:.1f}%)",
                command=lambda idx=idx: show_saliency_for_class(
                    idx, last_pil_gray
                ),
            )
            button.pack(side="top", fill="x", pady=1)
            class_buttons.append(button)
        show_saliency_for_class(int(top3_idx[0]), last_pil_gray)


master = tk.Tk()
master.title("Simvol_Uznavatel_9000")

title_font = tkfont.nametofont("TkDefaultFont").copy()
title_font.configure(family="Hack Nerd Font Mono", weight="bold", size=10)

my_canvas = tk.Canvas(
    master, width=WINDOW_WIDTH, height=WINDOW_HEIGHT, bg=BACKGROUND
)
my_canvas.pack(expand=tk.YES, fill=tk.BOTH)
my_canvas.bind("<B1-Motion>", draw)
my_canvas.bind("<ButtonPress-3>", make_change_color)

bottom_panel = tk.Frame(master)
bottom_panel.pack(side="bottom", fill="x", padx=10, pady=5)

controls_frame = tk.Frame(bottom_panel)
controls_frame.pack(side="left", anchor="nw")

buttons_frame = tk.Frame(controls_frame)
buttons_frame.pack(side="top", anchor="w")

tk.Button(buttons_frame, text="Analyze", command=recognize_image).grid(
    row=0, column=0, sticky="ew", padx=2, pady=2
)
tk.Button(buttons_frame, text="Clear", command=make_clear).grid(
    row=0, column=1, sticky="ew", padx=2, pady=2
)
tk.Button(
    buttons_frame, text="Increase radius", command=increase_draw_radius
).grid(row=1, column=0, sticky="ew", padx=2, pady=2)
tk.Button(
    buttons_frame, text="Decrease radius", command=decrease_draw_radius
).grid(row=1, column=1, sticky="ew", padx=2, pady=2)
tk.Button(
    buttons_frame,
    text="Runtime recognition",
    command=toggle_runtime_recognition,
).grid(row=2, column=0, columnspan=2, sticky="ew", padx=2, pady=2)
buttons_frame.grid_columnconfigure(0, uniform="buttons")
buttons_frame.grid_columnconfigure(1, uniform="buttons")

label_runtime_recognition_status = tk.Label(
    controls_frame, text=f"Runtime recognition: {runtime_recognition}"
)
label_runtime_recognition_status.pack(side="top", anchor="w", pady=(5, 0))

side_frame = tk.Frame(bottom_panel)
side_frame.pack(side="right", anchor="nw", padx=10, pady=5)

preview_row = tk.Frame(side_frame)
preview_row.pack(side="top")

preview_frame = tk.Frame(preview_row)
preview_frame.pack(side="left", padx=5)
tk.Label(preview_frame, text="", font=title_font).pack(side="top")
preview_label = tk.Label(preview_frame, bg="black")
preview_label.pack(side="top")
show_preview(Image.new("L", (28, 28), 0))

heatmap_frame = tk.Frame(preview_row)
heatmap_frame.pack(side="left", padx=5)
tk.Label(heatmap_frame, text="", font=title_font).pack(side="top")
heatmap_label = tk.Label(heatmap_frame, bg="black")
heatmap_label.pack(side="top")
show_heatmap(Image.new("RGB", (28, 28), (0, 0, 0)))

results_frame = tk.Frame(bottom_panel)
results_frame.pack(
    side="left", anchor="nw", padx=10, pady=5, fill="both", expand=True
)

label_model_recognition = tk.Label(
    results_frame,
    text="No results for now",
    font=("Arial", 14, "bold"),
    justify="left",
    anchor="w",
    wraplength=240,
)
label_model_recognition.pack(side="top", anchor="w")

classes_frame = tk.Frame(results_frame, width=240, height=100)
classes_frame.pack(side="top", anchor="w", pady=(5, 0))
classes_frame.pack_propagate(False)

master.title(f"Simvol_Uznavatel_9000 — {model_name}")

master.mainloop()
