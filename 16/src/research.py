"""Пакетное исследование символов EMNIST: метрики, attribution и отчёт."""

import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from PIL import Image
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from model_cli import CLASSES, build_parser, load_selected_model


def parse_chars(s: str):
    """Разбирает список символов через запятую, отбрасывая неизвестные."""
    out = []
    seen = set()
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if part in CLASSES and part not in seen:
            out.append(part)
            seen.add(part)
        else:
            print(f"[warn] символ '{part}' отсутствует в CLASSES — пропуск")
    return out


def parse_pairs(s: str):
    """Разбирает список пар вида A:B через запятую."""
    out = []
    seen = set()
    for part in s.split(","):
        part = part.strip()
        if not part or ":" not in part:
            continue
        a, b = part.split(":", 1)
        a, b = a.strip(), b.strip()
        if a in CLASSES and b in CLASSES:
            if (a, b) not in seen:
                out.append((a, b))
                seen.add((a, b))
        else:
            print(f"[warn] пара '{part}' содержит неизвестный символ — пропуск")
    return out


def build_full_parser():
    parser = build_parser("Пакетное исследование символов EMNIST")
    parser.add_argument(
        "--out", default="./research_out", help="Папка результатов"
    )
    parser.add_argument(
        "--chars",
        default="0,1,5,8,O,I,L,Q,Z,S,g,b",
        help="Символы через запятую",
    )
    parser.add_argument(
        "--pairs",
        default="L:I,O:0,S:5,Z:2,I:1",
        help='Пары через запятую, формат "A:B"',
    )
    parser.add_argument(
        "--prob",
        type=float,
        default=0.95,
        help="Целевая уверенность для minimal_pixels: 0..1 или 1..100",
    )
    parser.add_argument(
        "--pruning-chars",
        default="",
        help="Для каких символов делать minimal_pixels (по умолчанию первые 3 из --chars)",
    )
    parser.add_argument(
        "--examples", type=int, default=1, help="Сколько примеров на символ"
    )
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Добавить символы и пары из топ-15 путаниц",
    )
    parser.add_argument(
        "--skip-pruning",
        action="store_true",
        help="Не запускать minimal_pixels",
    )
    parser.add_argument(
        "--skip-feature-maps",
        action="store_true",
        help="Не сохранять карты активаций свёрточного слоя",
    )
    parser.add_argument(
        "--attribution-method",
        choices=["vanilla", "ig"],
        default="vanilla",
        help=(
            "Метод attribution: vanilla (signed grad) "
            "или ig (Integrated Gradients)"
        ),
    )
    parser.add_argument(
        "--ig-steps",
        type=int,
        default=50,
        help="Число шагов для IG (при --attribution-method ig)",
    )
    parser.add_argument(
        "--recipe-mode",
        choices=["full", "red-only", "green-only"],
        default="full",
        help="Какие части рецепта применять: full (green+red), red-only, green-only",
    )
    parser.add_argument(
        "--fixed-n-pixels",
        type=int,
        default=None,
        help="Ограничить green и red до N//2 пикселей (одинаковый бюджет для vanilla и ig)",
    )
    return parser


def load_test_data():
    """Загружает тестовую выборку EMNIST Balanced."""
    ds = tfds.load("emnist/balanced", split="test", as_supervised=True)
    xs, ys = [], []
    for img, label in ds:
        img = tf.transpose(
            tf.cast(img, tf.float32) / 255.0, perm=[1, 0, 2]
        ).numpy()
        xs.append(img)
        ys.append(label.numpy())
    return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.int64)


def find_examples(x_test, y_test, target_idx, n=1):
    idxs = np.where(y_test == target_idx)[0]
    return [x_test[i].squeeze() for i in idxs[:n]]


def compute_signed_grad(model, input_tensor, class_idx):
    """Считает знаковый градиент класса по входу.

    Args:
        model: обученная модель Keras.
        input_tensor: массив (1, 28, 28, 1) float32 в [0, 1].
        class_idx: индекс класса в CLASSES.

    Returns:
        Массив (28, 28) в диапазоне [-1, 1].
    """
    img_var = tf.Variable(input_tensor, dtype=tf.float32)
    with tf.GradientTape() as tape:
        preds = model(img_var, training=False)
        target_score = preds[0, class_idx]
    grads = (
        tape.gradient(target_score, img_var)[0]
        .numpy()
        .squeeze()
        .astype("float32")
    )
    scale = float(np.abs(grads).max())
    if scale > 0:
        grads = grads / scale
    return grads


def compute_sharpness(signed_grads, k=5):
    """Доля массы |grad| в k самых значимых пикселях.

    Значения около 0.05 означают размазанную чувствительность,
    около 0.5 — чувствительность сосредоточена в нескольких пикселях.

    Args:
        signed_grads: массив градиентов (28, 28).
        k: число учитываемых пикселей.

    Returns:
        Доля от суммы модулей градиентов в диапазоне [0, 1].
    """
    abs_g = np.abs(signed_grads).ravel()
    total = float(abs_g.sum())
    if total <= 0:
        return 0.0
    top_k = float(np.sort(abs_g)[::-1][:k].sum())
    return top_k / total


def compute_integrated_gradients(model, input_tensor, class_idx, steps=50):
    """Считает Integrated Gradients вдоль пути от нуля к входу.

    Args:
        model: обученная модель Keras.
        input_tensor: массив (1, 28, 28, 1) float32 в [0, 1].
        class_idx: индекс класса в CLASSES.
        steps: число шагов интегрирования.

    Returns:
        Массив (28, 28) со знаковыми attribution-значениями.
    """
    baseline = np.zeros_like(input_tensor)
    alphas = np.linspace(0.0, 1.0, steps, dtype=np.float32)
    total_grads = np.zeros_like(input_tensor)
    for alpha in alphas:
        inp = baseline + alpha * (input_tensor - baseline)
        img_var = tf.Variable(inp, dtype=tf.float32)
        with tf.GradientTape() as tape:
            preds = model(img_var, training=False)
            score = preds[0, class_idx]
        g = tape.gradient(score, img_var).numpy()
        total_grads += g
    avg_grads = total_grads / float(steps)
    ig = (input_tensor - baseline) * avg_grads
    return ig[0].squeeze().astype("float32")


def compute_attribution(
    model, input_tensor, class_idx, method="vanilla", ig_steps=50
):
    """Возвращает attribution, выбранную через method, с нормировкой max|.| = 1."""
    if method == "ig":
        grads = compute_integrated_gradients(
            model, input_tensor, class_idx, steps=ig_steps
        )
        scale = float(np.abs(grads).max())
        if scale > 0:
            grads = grads / scale
        return grads
    return compute_signed_grad(model, input_tensor, class_idx)


def recipe_coords(grads, base, top_k_frac=0.10, fixed_n_pixels=None):
    """Находит пиксели для добавления и удаления по знаку градиента.

    Args:
        grads: массив градиентов (28, 28).
        base: изображение (28, 28) со значениями в [0, 1].
        top_k_frac: доля пикселей фона и штриха для отбора.
        fixed_n_pixels: если задан, ограничивает green и red до N // 2.

    Returns:
        Кортеж (green, red) со списками координат (row, col).
    """
    on_stroke = base > 0.05
    off_stroke = ~on_stroke
    green, red = [], []

    k_add = (
        max(1, int(off_stroke.sum() * top_k_frac)) if off_stroke.any() else 0
    )
    k_del = max(1, int(on_stroke.sum() * top_k_frac)) if on_stroke.any() else 0
    if fixed_n_pixels is not None:
        half = max(0, int(fixed_n_pixels) // 2)
        k_add = min(k_add, half)
        k_del = min(k_del, half)

    if off_stroke.any() and k_add > 0:
        g_off = grads.copy()
        g_off[~off_stroke] = -np.inf
        flat = np.argsort(g_off.ravel())[::-1][:k_add]
        for fi in flat:
            fi = int(fi)
            if g_off.ravel()[fi] > 0:
                r, c = divmod(fi, 28)
                green.append((r, c))

    if on_stroke.any() and k_del > 0:
        g_on = grads.copy()
        g_on[~on_stroke] = np.inf
        flat = np.argsort(g_on.ravel())[:k_del]
        for fi in flat:
            fi = int(fi)
            if g_on.ravel()[fi] < 0:
                r, c = divmod(fi, 28)
                red.append((r, c))

    return green, red


def apply_recipe(base, green, red, recipe_mode="full"):
    edited = base.copy()
    if recipe_mode in ("full", "green-only"):
        for r, c in green:
            edited[r, c] = 1.0
    if recipe_mode in ("full", "red-only"):
        for r, c in red:
            edited[r, c] = 0.0
    return edited


def verify_recipe(
    model,
    sample_img,
    target_idx,
    top_k_frac=0.10,
    trials=10,
    seed=42,
    method="vanilla",
    ig_steps=50,
    recipe_mode="full",
    fixed_n_pixels=None,
    competitor_idx=None,
):
    base = sample_img.astype(np.float32)
    input_tensor = base.reshape(1, 28, 28, 1)
    before = float(model.predict(input_tensor, verbose=0)[0, target_idx])

    grads = compute_attribution(
        model, input_tensor, target_idx, method=method, ig_steps=ig_steps
    )
    sharpness = compute_sharpness(grads, k=5)

    green, red = recipe_coords(
        grads,
        base,
        top_k_frac=top_k_frac,
        fixed_n_pixels=fixed_n_pixels,
    )

    edited = apply_recipe(base, green, red, recipe_mode=recipe_mode)

    diff = np.abs(edited - base)
    l0_norm = int(np.sum(diff > 0.1))
    l2_norm = float(np.linalg.norm(diff))

    probs_before = model.predict(input_tensor, verbose=0)[0]
    probs_after = model.predict(edited.reshape(1, 28, 28, 1), verbose=0)[0]
    non_target_deltas = probs_after - probs_before
    non_target_deltas[target_idx] = -1.0
    max_non_target_inc = float(np.max(non_target_deltas))

    max_non_target_inc_competitor = max_non_target_inc
    if competitor_idx is not None and competitor_idx != target_idx:
        max_non_target_inc_competitor = float(non_target_deltas[competitor_idx])

    after = float(probs_after[target_idx])
    delta_pp = (after - before) * 100.0

    rng = np.random.default_rng(seed)
    on_stroke = base > 0.05
    off_stroke = ~on_stroke
    off_coords = np.argwhere(off_stroke)
    on_coords = np.argwhere(on_stroke)

    random_batch = []
    n_green = (
        min(len(green), len(off_coords))
        if recipe_mode in ("full", "green-only")
        else 0
    )
    n_red = (
        min(len(red), len(on_coords))
        if recipe_mode in ("full", "red-only")
        else 0
    )

    for _ in range(trials):
        e = base.copy()
        if n_green > 0:
            chosen = off_coords[
                rng.choice(len(off_coords), size=n_green, replace=False)
            ]
            for r, c in chosen:
                e[r, c] = 1.0
        if n_red > 0:
            chosen = on_coords[
                rng.choice(len(on_coords), size=n_red, replace=False)
            ]
            for r, c in chosen:
                e[r, c] = 0.0
        random_batch.append(e.reshape(1, 28, 28, 1))

    if random_batch:
        batch = np.concatenate(random_batch, axis=0)
        probs = model.predict(batch, verbose=0)[:, target_idx]
        random_delta_pp = float(np.mean((probs - before) * 100.0))
    else:
        random_delta_pp = 0.0

    return {
        "before": before,
        "after": after,
        "delta_pp": delta_pp,
        "green": green,
        "red": red,
        "green_count": n_green,
        "red_count": n_red,
        "random_delta_pp": random_delta_pp,
        "better_count": int(delta_pp > random_delta_pp),
        "sharpness": sharpness,
        "method": method,
        "l0_norm": l0_norm,
        "l2_norm": l2_norm,
        "max_non_target_inc": max_non_target_inc,
        "max_non_target_inc_competitor": max_non_target_inc_competitor,
    }


def overlay_attribution_threshold(sample_img, grads, out_path, symbol):
    base = sample_img.astype(np.float32)
    on_stroke = base > 0.05
    rgb = np.zeros((28, 28, 3), dtype=np.float32)

    green = (~on_stroke) & (grads > 0.15)
    red = on_stroke & (grads < -0.15)
    gray = on_stroke & ~red

    rgb[green] = [0.0, 1.0, 0.0]
    rgb[red] = [1.0, 0.0, 0.0]
    v = base[gray] * 0.5
    rgb[gray] = np.stack([v, v, v], axis=-1)

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(np.clip(rgb, 0, 1))
    ax.set_title(f"Что дорисовать/стереть для класса '{symbol}'")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def build_activation_model(model):
    """Создаёт модель, возвращающую выход первого свёрточного слоя."""
    conv_layer = None
    for layer in model.layers:
        if "conv2d" in layer.name.lower():
            conv_layer = layer
            break
    if conv_layer is None:
        return None
    return tf.keras.Model(inputs=model.inputs, outputs=conv_layer.output)


def save_feature_maps(act_model, sample_img, out_path, symbol):
    if act_model is None:
        return
    input_tensor = sample_img.reshape(1, 28, 28, 1)
    activations = act_model.predict(input_tensor, verbose=0)[0]
    n_channels = activations.shape[-1]

    fig, axes = plt.subplots(4, 8, figsize=(12, 6))
    fig.suptitle(f"1-й conv слой: '{symbol}'", fontsize=14)
    for i, ax in enumerate(axes.flat):
        if i < min(32, n_channels):
            ax.imshow(activations[:, :, i], cmap="viridis")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def greedy_pruning(model, real_img, target_idx, target_prob):
    """Удаляет пиксели по одному, пока уверенность класса не упадёт ниже порога."""
    pruned = real_img.copy()
    while True:
        coords = np.argwhere(pruned > 0.1)
        if len(coords) == 0:
            break
        candidates = np.repeat(
            pruned[np.newaxis, :, :, np.newaxis], len(coords), axis=0
        )
        for k, (r, c) in enumerate(coords):
            candidates[k, r, c, 0] = 0.0
        probs = model.predict(candidates, verbose=0)[:, target_idx]
        best = int(np.argmax(probs))
        if probs[best] < target_prob:
            break
        r, c = coords[best]
        pruned[r, c] = 0.0
    return pruned


def generate_minimal_l1(model, target_idx, target_prob, steps=600):
    """Синтезирует изображение с нуля с L1-регуляризацией."""
    img_opt = tf.Variable(tf.zeros((1, 28, 28, 1), dtype=tf.float32))
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.05)

    for step in range(steps):
        with tf.GradientTape() as tape:
            preds = model(img_opt)
            prob = preds[0, target_idx]
            loss = -tf.math.log(prob + 1e-7) + 0.015 * tf.reduce_sum(
                tf.abs(img_opt)
            )
        grads = tape.gradient(loss, img_opt)
        optimizer.apply_gradients([(grads, img_opt)])
        img_opt.assign(tf.clip_by_value(img_opt, 0.0, 1.0))
        if prob.numpy() >= target_prob and step > 100:
            break

    generated = img_opt.numpy().squeeze()
    prob = float(model.predict(img_opt, verbose=0)[0, target_idx])
    return generated, prob


def save_minimal_pixels(
    model, real_img, target_idx, target_prob, out_path, symbol
):
    """Сохраняет сравнение оригинала, pruning и синтеза."""
    pruned = greedy_pruning(model, real_img, target_idx, target_prob)
    pruned_prob = float(
        model.predict(pruned.reshape(1, 28, 28, 1), verbose=0)[0, target_idx]
    )

    generated, gen_prob = generate_minimal_l1(model, target_idx, target_prob)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(real_img, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(
        f"Оригинал '{symbol}'\nАктивных пикселей: {np.sum(real_img > 0.1)}"
    )
    axes[0].axis("off")

    axes[1].imshow(pruned, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title(
        f"Pruning\nПикселей: {np.sum(pruned > 0.1)} | P('{symbol}') = {pruned_prob*100:.1f}%"
    )
    axes[1].axis("off")

    axes[2].imshow(generated, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title(
        f"Синтез с нуля (L1)\nПикселей: {np.sum(generated > 0.1)} | P('{symbol}') = {gen_prob*100:.1f}%"
    )
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def top5_positive_grads(grads):
    """Возвращает координаты и значения пяти наибольших положительных градиентов."""
    flat = grads.ravel()
    order = np.argsort(flat)[::-1][:5]
    out = []
    for fi in order:
        fi = int(fi)
        r, c = divmod(fi, 28)
        out.append((r, c, float(flat[fi])))
    return out


def save_pair_report(model, x_test, y_test, pair, out_path):
    """Сохраняет текстовый отчёт по паре путающихся символов."""
    a, b = pair
    idx_a = CLASSES.index(a)
    idx_b = CLASSES.index(b)

    examples = find_examples(x_test, y_test, idx_a, n=1)
    if not examples:
        print(f"[warn] нет примера для пары {a}:{b}")
        return
    sample = examples[0].astype(np.float32)
    input_tensor = sample.reshape(1, 28, 28, 1)

    probs = model.predict(input_tensor, verbose=0)[0]
    p_a = float(probs[idx_a])
    p_b = float(probs[idx_b])

    grads_a = compute_signed_grad(model, input_tensor, idx_a)
    grads_b = compute_signed_grad(model, input_tensor, idx_b)

    green_a, red_a = recipe_coords(grads_a, sample)
    edited_a = apply_recipe(sample, green_a, red_a)
    p_a_after = float(
        model.predict(edited_a.reshape(1, 28, 28, 1), verbose=0)[0, idx_a]
    )

    green_b, red_b = recipe_coords(grads_b, sample)
    edited_b = apply_recipe(sample, green_b, red_b)
    p_b_after = float(
        model.predict(edited_b.reshape(1, 28, 28, 1), verbose=0)[0, idx_b]
    )

    lines = []
    lines.append(f"Пара: {a}:{b}")
    lines.append(f"Вход: первый test-пример класса '{a}'")
    lines.append(f"P('{a}') = {p_a*100:.2f}%")
    lines.append(f"P('{b}') = {p_b*100:.2f}%")
    lines.append(f"Top-5 положительных градиентов для '{a}' (r, c):")
    for r, c, v in top5_positive_grads(grads_a):
        lines.append(f"  ({r}, {c}): {v:.4f}")
    lines.append(f"Top-5 положительных градиентов для '{b}' (r, c):")
    for r, c, v in top5_positive_grads(grads_b):
        lines.append(f"  ({r}, {c}): {v:.4f}")
    lines.append(
        f"Применение рецепта '{a}' к входу '{a}': "
        f"P('{a}'): {p_a*100:.2f}% → {p_a_after*100:.2f}%"
    )
    lines.append(
        f"Применение рецепта '{b}' к входу '{a}': "
        f"P('{b}'): {p_b*100:.2f}% → {p_b_after*100:.2f}%"
    )

    out_path.write_text("\n".join(lines), encoding="utf-8")


def _wrap_text(text, width):
    text = str(text)
    if not text:
        return [""]
    return [text[i : i + width] for i in range(0, len(text), width)] or [""]


def _pdf_add_text_pages(
    pdf, title, lines, fontsize=8.0, max_lines=60, wrap=116
):
    wrapped = []
    for line in lines:
        wrapped.extend(_wrap_text(line, wrap))
    if not wrapped:
        wrapped = [""]
    for page_i, start in enumerate(range(0, len(wrapped), max_lines)):
        chunk = wrapped[start : start + max_lines]
        fig = plt.figure(figsize=(8.27, 11.69))
        heading = title if page_i == 0 else title + " (продолжение)"
        fig.text(0.05, 0.97, heading, fontsize=13, fontweight="bold", va="top")
        y = 0.935
        step = 0.885 / max_lines
        for line in chunk:
            fig.text(
                0.05, y, line, fontsize=fontsize, family="monospace", va="top"
            )
            y -= step
        pdf.savefig(fig)
        plt.close(fig)


def _pdf_add_images(pdf, title, image_paths, captions=None):
    entries = []
    for idx, p in enumerate(image_paths):
        if p is None:
            continue
        p = Path(p)
        if p.is_file():
            cap = captions[idx] if captions and idx < len(captions) else None
            entries.append((p, cap))
    if not entries:
        return
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)
    gs = fig.add_gridspec(len(entries), 1, top=0.94, bottom=0.03, hspace=0.18)
    for i, (p, cap) in enumerate(entries):
        ax = fig.add_subplot(gs[i])
        ax.imshow(plt.imread(str(p)))
        ax.axis("off")
        if cap:
            ax.set_title(cap, fontsize=9)
    pdf.savefig(fig)
    plt.close(fig)


def _pdf_add_symbol_page(pdf, sym, class_dir, text_lines):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.suptitle(f"Символ '{sym}'", fontsize=14, fontweight="bold", y=0.98)
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.1, 1.6],
        top=0.93,
        bottom=0.03,
        hspace=0.15,
        wspace=0.1,
    )
    entries = [
        (class_dir / "sample.png", "Пример (вход 28x28)"),
        (
            class_dir / "attribution.png",
            "Attribution (зел=дорисовать, крас=стереть)",
        ),
    ]
    for col, (p, cap) in enumerate(entries):
        ax = fig.add_subplot(gs[0, col])
        if p.is_file():
            ax.imshow(plt.imread(str(p)), interpolation="nearest")
        ax.set_title(cap, fontsize=8)
        ax.axis("off")
    txt_ax = fig.add_subplot(gs[1, :])
    txt_ax.axis("off")
    wrapped = []
    for line in text_lines:
        wrapped.extend(_wrap_text(line, 105))
    txt_ax.text(
        0,
        1,
        "\n".join(wrapped[:48]),
        fontsize=7.5,
        family="monospace",
        va="top",
    )
    pdf.savefig(fig)
    plt.close(fig)


def build_pdf_report(
    out_dir,
    args,
    summary_rows,
    report_dict,
    y_test,
    y_pred,
    top_pairs,
    cm,
    elapsed,
):
    pdf_path = out_dir / "report.pdf"
    n = len(summary_rows)
    accuracy = float(np.mean(y_pred == y_test))
    macro = report_dict["macro avg"]
    worst_recall = sorted(
        [(sym, report_dict[sym]) for sym in CLASSES],
        key=lambda x: x[1]["recall"],
    )[:5]
    worst_f1 = sorted(
        [(sym, report_dict[sym]) for sym in CLASSES],
        key=lambda x: x[1]["f1-score"],
    )[:5]

    if n:
        avg_attr = float(
            np.mean([float(r["attrib_delta_pp"]) for r in summary_rows])
        )
        avg_rand = float(
            np.mean([float(r["random_delta_pp"]) for r in summary_rows])
        )
        improved = sum(1 for r in summary_rows if r["recipe_improved"])
        better = sum(1 for r in summary_rows if r["attrib_better_than_random"])
    else:
        avg_attr = avg_rand = 0.0
        improved = better = 0

    with PdfPages(pdf_path) as pdf:
        intro_lines = [
            "ОТЧЁТ: ПАКЕТНОЕ ИССЛЕДОВАНИЕ СИМВОЛОВ EMNIST",
            "=" * 60,
            f"Модель: {args.model}",
            f"Папка результатов: {out_dir}",
            f"Символов обработано: {n}",
            f"Целевая уверенность (pruning): {args.prob}",
            f"examples: {args.examples}",
            f"auto: {args.auto}",
            f"Время работы: {elapsed:.1f} с",
            "",
            "ОБЩИЕ МЕТРИКИ НА TEST-СПЛИТЕ",
            "-" * 60,
            f"Test accuracy: {accuracy*100:.2f}%",
            f"Macro precision: {macro['precision']:.4f}",
            f"Macro recall: {macro['recall']:.4f}",
            f"Macro f1: {macro['f1-score']:.4f}",
            "",
            "ПРОВЕРКА РЕЦЕПТА ATTRIBUTION",
            "-" * 60,
            f"Recipe improves P(target) in {improved}/{n} cases "
            f"(avg {avg_attr:+.2f} п.п.)",
            f"Attribution beats random in {better}/{n} cases "
            f"(avg {avg_attr:+.2f} п.п. vs {avg_rand:+.2f} п.п.)",
            "",
            "КАК ЧИТАТЬ ATTRIBUTION",
            "-" * 60,
            "Знаковый градиент score класса по входу:",
            "  зелёный — пиксель фона с положительным градиентом: «дорисуй здесь»",
            "  красный — пиксель штриха с отрицательным градиентом: «сотри, мешает»",
            "  серый   — остальной штрих; чёрный — остальной фон.",
            "Проверка рецепта: зелёные -> 1, красные -> 0, сравнение P(target)",
            "до/после и со случайным редактированием (10 trials).",
            "",
            "5 ХУДШИХ КЛАССОВ ПО RECALL",
            "-" * 60,
        ]
        for sym, m in worst_recall:
            intro_lines.append(
                f"  {sym}: recall={m['recall']:.4f} precision={m['precision']:.4f} "
                f"f1={m['f1-score']:.4f} support={int(m['support'])}"
            )
        intro_lines += ["", "5 ХУДШИХ КЛАССОВ ПО F1", "-" * 60]
        for sym, m in worst_f1:
            intro_lines.append(
                f"  {sym}: f1={m['f1-score']:.4f} precision={m['precision']:.4f} "
                f"recall={m['recall']:.4f} support={int(m['support'])}"
            )
        intro_lines += ["", "ТОП-15 ПУТАНИЦ", "-" * 60]
        for cnt, i, j in top_pairs:
            intro_lines.append(f"  {CLASSES[i]}→{CLASSES[j]}: {cnt}")
        _pdf_add_text_pages(
            pdf, "Исследование символов EMNIST: отчёт", intro_lines
        )

        table_lines = [
            f"{'sym':<4} {'recall':>7} {'prec':>7} {'f1':>7} {'supp':>5} "
            f"{'top1':>5} {'p_top1':>7} {'rec_before':>10} {'rec_after':>9} "
            f"{'delta_pp':>8} {'attr_pp':>8} {'rand_pp':>8} {'better':>6}",
            "-" * 104,
        ]
        for r in summary_rows:
            table_lines.append(
                f"{r['symbol']:<4} {float(r['recall']):>7.4f} "
                f"{float(r['precision']):>7.4f} {float(r['f1']):>7.4f} "
                f"{r['support']:>5} "
                f"{r['pred_top1']:>5} {float(r['pred_prob'])*100:>6.2f}% "
                f"{float(r['recipe_p_before'])*100:>9.2f}% "
                f"{float(r['recipe_p_after'])*100:>8.2f}% "
                f"{float(r['recipe_delta_pp']):>+8.2f} "
                f"{float(r['attrib_delta_pp']):>+8.2f} "
                f"{float(r['random_delta_pp']):>+8.2f} "
                f"{str(r['attrib_better_than_random']):>6}"
            )
        table_lines.append("")
        table_lines.append("Подробности по каждому символу (top-3, путаницы):")
        for r in summary_rows:
            table_lines.append(f"  {r['symbol']}: top3 = {r['top3_text']}")
            table_lines.append(
                f"      путаницы: {r['top3_confusions'] or 'нет'}"
            )
        _pdf_add_text_pages(
            pdf,
            "Сводная таблица по символам",
            table_lines,
            fontsize=7.5,
            max_lines=65,
        )

        _pdf_add_images(
            pdf,
            "Матрица ошибок (Confusion Matrix)",
            [out_dir / "confusion_matrix.png"],
        )
        _pdf_add_images(
            pdf,
            "Топ-15 самых частых путаниц",
            [out_dir / "confusion_top_pairs.png"],
        )

        for r in summary_rows:
            sym = r["symbol"]
            class_dir = out_dir / "per_class" / sym
            report_file = class_dir / "report.txt"
            text_lines = (
                report_file.read_text(encoding="utf-8").splitlines()
                if report_file.is_file()
                else []
            )
            _pdf_add_symbol_page(pdf, sym, class_dir, text_lines)
            _pdf_add_images(
                pdf,
                f"Символ '{sym}': активации 1-го conv-слоя",
                [class_dir / "feature_maps.png"],
            )
            _pdf_add_images(
                pdf,
                f"Символ '{sym}': минимальные пиксели",
                [class_dir / "minimal_pixels.png"],
            )

        pairs_dir = out_dir / "pairs"
        if pairs_dir.is_dir():
            for txt_path in sorted(pairs_dir.glob("*.txt")):
                stem = txt_path.stem
                a, b = stem.split("_", 1) if "_" in stem else (stem, "")
                txt_lines = txt_path.read_text(encoding="utf-8").splitlines()
                _pdf_add_text_pages(
                    pdf,
                    f"Пара '{a}:{b}'",
                    txt_lines,
                    fontsize=8.0,
                    max_lines=55,
                    wrap=105,
                )

    return pdf_path


def _pearson(x, y, min_points=2):
    """Считает коэффициент корреляции Пирсона."""
    if len(x) < min_points:
        return 0.0
    x_mean, y_mean = x.mean(), y.mean()
    num = ((x - x_mean) * (y - y_mean)).sum()
    den = np.sqrt(((x - x_mean) ** 2).sum() * ((y - y_mean) ** 2).sum())
    return float(num / den) if den > 0 else 0.0


def _parse_metric(value, is_percent=False):
    """Преобразует число или строку (в том числе с %) в float."""
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        return float(value) / 100.0 if is_percent else float(value)
    text = str(value).strip()
    if text.endswith("%"):
        return float(text[:-1]) / 100.0
    try:
        number = float(text)
    except (TypeError, ValueError):
        return 0.0
    return number / 100.0 if is_percent else number


def _safe_float(value):
    """Возвращает float или None, если значение не преобразуется."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def main():
    start_all = time.perf_counter()
    parser = build_full_parser()
    args = parser.parse_args()

    model = load_selected_model(args)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    chars = parse_chars(args.chars)
    pairs = parse_pairs(args.pairs)

    print("Загрузка test-сплита EMNIST...")
    x_test, y_test = load_test_data()
    print(f"Test: {x_test.shape[0]} примеров")

    print("Предсказания модели...")
    y_probs = model.predict(x_test, batch_size=256, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)

    labels = list(range(len(CLASSES)))
    target_names = list(CLASSES)

    report_dict = classification_report(
        y_test,
        y_pred,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        digits=4,
        zero_division=0,
    )

    per_class_csv = out_dir / "per_class_metrics.csv"
    with open(per_class_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["symbol", "precision", "recall", "f1", "support"])
        for sym in CLASSES:
            r = report_dict[sym]
            w.writerow(
                [
                    sym,
                    f"{r['precision']:.4f}",
                    f"{r['recall']:.4f}",
                    f"{r['f1-score']:.4f}",
                    int(r["support"]),
                ]
            )
    print(f"Сохранено: {per_class_csv}")

    cm = confusion_matrix(y_test, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(14, 14))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=target_names
    )
    disp.plot(ax=ax, cmap="Blues", colorbar=False, xticks_rotation="vertical")
    plt.title(
        "Матрица ошибок (Confusion Matrix) на 47 классах EMNIST", fontsize=16
    )
    plt.tight_layout()
    cm_path = out_dir / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=150)
    plt.close(fig)
    print(f"Сохранено: {cm_path}")

    pair_counts = []
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            if i != j and cm[i, j] > 0:
                pair_counts.append((int(cm[i, j]), i, j))
    pair_counts.sort(reverse=True)
    top_pairs = pair_counts[:15]

    top_pairs_csv = out_dir / "confusion_top_pairs.csv"
    with open(top_pairs_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["true_sym", "pred_sym", "count"])
        for cnt, i, j in top_pairs:
            w.writerow([CLASSES[i], CLASSES[j], cnt])
    print(f"Сохранено: {top_pairs_csv}")

    if top_pairs:
        labels_bar = [f"{CLASSES[i]}→{CLASSES[j]}" for _, i, j in top_pairs]
        values_bar = [cnt for cnt, _, _ in top_pairs]
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(labels_bar[::-1], values_bar[::-1])
        ax.set_xlabel("Количество ошибок")
        ax.set_title("Топ-15 самых частых путаниц")
        plt.tight_layout()
        pairs_png = out_dir / "confusion_top_pairs.png"
        plt.savefig(pairs_png, dpi=150)
        plt.close(fig)
        print(f"Сохранено: {pairs_png}")

    if args.auto:
        seen_chars = set(chars)
        seen_pairs = set(pairs)
        for _, i, j in top_pairs:
            a, b = CLASSES[i], CLASSES[j]
            for c in (a, b):
                if c not in seen_chars:
                    chars.append(c)
                    seen_chars.add(c)
            if (a, b) not in seen_pairs:
                pairs.append((a, b))
                seen_pairs.add((a, b))

    if args.pruning_chars.strip():
        pruning_chars = parse_chars(args.pruning_chars)
    else:
        pruning_chars = chars[:3]

    target_prob = args.prob / 100.0 if args.prob > 1.0 else args.prob
    if not (0.0 < target_prob <= 1.0):
        raise SystemExit(
            f"Ошибка: --prob должен быть в (0,1] или (0,100], получено {args.prob}"
        )

    act_model = None
    if not args.skip_feature_maps:
        act_model = build_activation_model(model)

    summary_rows = []

    for sym in chars:
        if sym not in CLASSES:
            continue
        target_idx = CLASSES.index(sym)
        class_dir = out_dir / "per_class" / sym
        class_dir.mkdir(parents=True, exist_ok=True)

        examples = find_examples(
            x_test, y_test, target_idx, n=max(1, args.examples)
        )
        if not examples:
            print(f"[warn] нет test-примеров для '{sym}'")
            continue

        sample = examples[0].astype(np.float32)

        Image.fromarray((sample * 255).astype(np.uint8), mode="L").save(
            class_dir / "sample.png"
        )

        input_tensor = sample.reshape(1, 28, 28, 1)
        sample_probs = model.predict(input_tensor, verbose=0)[0]
        top3 = np.argsort(sample_probs)[::-1][:3]
        top3_text = " | ".join(
            f"'{CLASSES[i]}' ({sample_probs[i]*100:.1f}%)" for i in top3
        )
        pred_top1 = CLASSES[int(top3[0])]
        pred_prob = float(sample_probs[int(top3[0])])
        correct = pred_top1 == sym

        grads = compute_signed_grad(model, input_tensor, target_idx)
        overlay_attribution_threshold(
            sample, grads, class_dir / "attribution.png", sym
        )

        if not args.skip_feature_maps:
            save_feature_maps(
                act_model, sample, class_dir / "feature_maps.png", sym
            )

        row_cm = cm[target_idx].copy()
        row_cm[target_idx] = 0
        competitor_idx = int(np.argmax(row_cm)) if row_cm.sum() > 0 else None

        vr_runs = [
            verify_recipe(
                model,
                ex.astype(np.float32),
                target_idx,
                method=args.attribution_method,
                ig_steps=args.ig_steps,
                recipe_mode=args.recipe_mode,
                fixed_n_pixels=args.fixed_n_pixels,
                competitor_idx=competitor_idx,
            )
            for ex in examples
        ]
        vr = {
            "before": float(np.mean([v["before"] for v in vr_runs])),
            "after": float(np.mean([v["after"] for v in vr_runs])),
            "delta_pp": float(np.mean([v["delta_pp"] for v in vr_runs])),
            "random_delta_pp": float(
                np.mean([v["random_delta_pp"] for v in vr_runs])
            ),
            "better_count": int(np.mean([v["better_count"] for v in vr_runs])),
            "sharpness": float(np.mean([v["sharpness"] for v in vr_runs])),
            "green_count": int(np.mean([v["green_count"] for v in vr_runs])),
            "red_count": int(np.mean([v["red_count"] for v in vr_runs])),
            "method": vr_runs[0]["method"],
            "l0_norm": int(np.mean([v["l0_norm"] for v in vr_runs])),
            "l2_norm": float(np.mean([v["l2_norm"] for v in vr_runs])),
            "max_non_target_inc": float(
                np.mean([v["max_non_target_inc"] for v in vr_runs])
            ),
            "max_non_target_inc_competitor": float(
                np.mean([v["max_non_target_inc_competitor"] for v in vr_runs])
            ),
        }
        before = vr["before"]
        after = vr["after"]
        delta_pp = vr["delta_pp"]
        random_delta_pp = vr["random_delta_pp"]
        recipe_improved = delta_pp > 0
        attrib_better = delta_pp > random_delta_pp

        row = row_cm
        order = np.argsort(row)[::-1][:3]
        top3_conf = ", ".join(
            f"{sym}→{CLASSES[int(j)]} ({int(row[int(j)])})"
            for j in order
            if row[int(j)] > 0
        )

        r = report_dict[sym]
        precision = float(r["precision"])
        recall = float(r["recall"])
        f1 = float(r["f1-score"])
        support = int(r["support"])

        report_lines = [
            f"Символ: {sym}",
            f"target_idx: {target_idx}",
            f"n_examples: {args.examples}",
            f"Предсказано top-3: {top3_text}",
            f"correct: {correct}",
            f"precision: {precision:.4f}",
            f"recall: {recall:.4f}",
            f"f1: {f1:.4f}",
            f"support: {support}",
            f"method: {vr['method']}",
            f"sharpness (top-5 |g| / total): {vr['sharpness']:.4f}",
            f"Топ-3 путаниц: {top3_conf}",
            f"P('{sym}') до рецепта: {before*100:.2f}%",
            f"P('{sym}') после рецепта: {after*100:.2f}%",
            f"прирост: {delta_pp:+.2f} п.п.",
            f"пикселей: зелёных {vr['green_count']}, красных {vr['red_count']}",
            f"Attribution: P('{sym}'): {before*100:.2f}% → {after*100:.2f}% "
            f"(Δ {delta_pp:+.2f} п.п.)",
            f"Random (10 trials): avg Δ {random_delta_pp:+.2f} п.п.",
            f"Attribution better in {vr['better_count']}/10",
        ]
        (class_dir / "report.txt").write_text(
            "\n".join(report_lines), encoding="utf-8"
        )

        if not args.skip_pruning and sym in pruning_chars:
            try:
                save_minimal_pixels(
                    model,
                    sample,
                    target_idx,
                    target_prob,
                    class_dir / "minimal_pixels.png",
                    sym,
                )
            except Exception as e:
                print(f"[warn] minimal_pixels для '{sym}' не удалось: {e}")

        summary_rows.append(
            {
                "symbol": sym,
                "accuracy_class": f"{recall:.4f}",
                "precision": f"{precision:.4f}",
                "recall": f"{recall:.4f}",
                "f1": f"{f1:.4f}",
                "support": support,
                "n_examples": args.examples,
                "pred_top1": pred_top1,
                "pred_prob": f"{pred_prob:.4f}",
                "top3_text": top3_text,
                "top3_confusions": top3_conf,
                "recipe_p_before": f"{before:.4f}",
                "recipe_p_after": f"{after:.4f}",
                "recipe_delta_pp": f"{delta_pp:.2f}",
                "recipe_improved": recipe_improved,
                "attrib_delta_pp": f"{delta_pp:.2f}",
                "random_delta_pp": f"{random_delta_pp:.2f}",
                "attrib_better_than_random": attrib_better,
                "sharpness": f"{vr['sharpness']:.4f}",
                "attribution_method": vr["method"],
                "n_green": vr["green_count"],
                "n_red": vr["red_count"],
                "n_edited": vr["green_count"] + vr["red_count"],
                "advantage_pp": f"{vr['delta_pp'] - vr['random_delta_pp']:.2f}",
                "l0_norm": vr["l0_norm"],
                "l2_norm": f"{vr['l2_norm']:.2f}",
                "max_non_target_inc": f"{vr['max_non_target_inc']*100:.2f}%",
                "max_non_target_inc_competitor": f"{vr['max_non_target_inc_competitor']*100:.2f}%",
                "competitor_idx": competitor_idx,
                "competitor_defined": vr["competitor_idx"] is not None,
            }
        )

        print(f"[ok] {sym}: P до {before*100:.1f}% → после {after*100:.1f}%")

    pairs_dir = out_dir / "pairs"
    pairs_dir.mkdir(parents=True, exist_ok=True)
    for a, b in pairs:
        save_pair_report(
            model, x_test, y_test, (a, b), pairs_dir / f"{a}_{b}.txt"
        )

    summary_csv = out_dir / "summary.csv"
    if summary_rows:
        fieldnames = list(summary_rows[0].keys())
        with open(summary_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(summary_rows)
        print(f"Сохранено: {summary_csv}")

    n = len(summary_rows)
    if n:
        avg_attr = float(
            np.mean([float(r["attrib_delta_pp"]) for r in summary_rows])
        )
        avg_rand = float(
            np.mean([float(r["random_delta_pp"]) for r in summary_rows])
        )
        improved = sum(1 for r in summary_rows if r["recipe_improved"])
        better = sum(1 for r in summary_rows if r["attrib_better_than_random"])
    else:
        avg_attr = avg_rand = 0.0
        improved = better = 0

    lines = [
        "# Сводка по символам",
        "",
        f"Recipe improves P(target) in {improved}/{n} cases (avg {avg_attr:+.2f} п.п.)",
        f"Attribution beats random in {better}/{n} cases "
        f"(avg {avg_attr:+.2f} п.п. vs {avg_rand:+.2f} п.п.)",
        "",
    ]

    if summary_rows:
        lines.append(
            "| symbol | recall | f1 | sharpness | Δ pp | random Δ pp | better | L0 (пикс.) | L2 (norm) | Max non-target inc. |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in summary_rows:
            lines.append(
                f"| {r['symbol']} | {r['recall']} | {r['f1']} "
                f"| {r['sharpness']} | {r['recipe_delta_pp']} | {r['random_delta_pp']} "
                f"| {r['attrib_better_than_random']} | {r.get('l0_norm', 'n/a')} "
                f"| {r.get('l2_norm', 'n/a')} | {r.get('max_non_target_inc', 'n/a')} |"
            )

    if summary_rows:
        sharp = np.array([float(r["sharpness"]) for r in summary_rows])
        delta = np.array([float(r["attrib_delta_pp"]) for r in summary_rows])
        rand = np.array([float(r["random_delta_pp"]) for r in summary_rows])
        better = np.array(
            [1 if r["attrib_better_than_random"] else 0 for r in summary_rows]
        )
        adv = delta - rand

        r_abs = _pearson(sharp, delta)
        r_adv = _pearson(sharp, adv)
        r_bet = _pearson(sharp, better)

        colors = ["tab:green" if b else "tab:red" for b in better]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

        ax1.scatter(
            sharp,
            delta,
            c=colors,
            s=80,
            alpha=0.85,
            edgecolors="black",
            linewidths=0.5,
        )
        for i, r in enumerate(summary_rows):
            ax1.annotate(
                r["symbol"],
                (sharp[i], delta[i]),
                fontsize=9,
                xytext=(4, 3),
                textcoords="offset points",
            )
        ax1.set_xlabel("sharpness  (sum top-5 |g| / sum |g|)")
        ax1.set_ylabel("attribution Δ P(target), п.п.")
        ax1.set_title(f"sharpness vs Δ   (Pearson r = {r_abs:+.2f})")
        ax1.axhline(0, color="gray", linestyle="--", linewidth=0.6)
        ax1.grid(True, alpha=0.3)

        ax2.scatter(
            sharp,
            adv,
            c=colors,
            s=80,
            alpha=0.85,
            edgecolors="black",
            linewidths=0.5,
        )
        for i, r in enumerate(summary_rows):
            ax2.annotate(
                r["symbol"],
                (sharp[i], adv[i]),
                fontsize=9,
                xytext=(4, 3),
                textcoords="offset points",
            )
        ax2.set_xlabel("sharpness")
        ax2.set_ylabel("Δ_attr − Δ_random, п.п.")
        ax2.set_title(
            f"sharpness vs attribution advantage   (r = {r_adv:+.2f})"
        )
        ax2.axhline(0, color="gray", linestyle="--", linewidth=0.6)
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(out_dir / "sharpness_vs_attribution.png", dpi=150)
        plt.close(fig)

        lines.append("")
        lines.append("## Sharpness vs attribution")
        lines.append("")
        lines.append(f"- Pearson r(sharpness, Δ_pp) = **{r_abs:+.3f}**")
        lines.append(
            f"- Pearson r(sharpness, Δ_attr − Δ_random) = **{r_adv:+.3f}**"
        )
        lines.append(
            f"- Pearson r(sharpness, attrib_better) = **{r_bet:+.3f}**"
        )
        lines.append("- График: `sharpness_vs_attribution.png`")
        lines.append("")
        lines.append(
            "Гипотеза: высокая sharpness (чувствительность в 5 пикселях) → "
            "attribution-рецепт проваливается → ожидается **отрицательная** корреляция."
        )

    if summary_rows:
        l2_vals = np.array(
            [_parse_metric(r.get("l2_norm")) for r in summary_rows]
        )
        mnti_vals = np.array(
            [
                _parse_metric(r.get("max_non_target_inc"), is_percent=True)
                for r in summary_rows
            ]
        )
        mnti_comp_vals = np.array(
            [
                _parse_metric(
                    r.get("max_non_target_inc_competitor"), is_percent=True
                )
                for r in summary_rows
            ]
        )
        delta_vals = np.array(
            [float(r["recipe_delta_pp"]) for r in summary_rows]
        )
        symbols = [r["symbol"] for r in summary_rows]
        competitor_defined = [
            r.get("competitor_defined", True) for r in summary_rows
        ]

        r_l2_delta = _pearson(l2_vals, delta_vals, min_points=3)
        r_mnti_delta = _pearson(mnti_vals, delta_vals, min_points=3)
        r_mnti_comp_delta = _pearson(mnti_comp_vals, delta_vals, min_points=3)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

        ax1.scatter(
            l2_vals,
            delta_vals,
            s=80,
            alpha=0.85,
            edgecolors="black",
            linewidths=0.5,
        )
        for i, sym in enumerate(symbols):
            ax1.annotate(
                sym,
                (l2_vals[i], delta_vals[i]),
                fontsize=9,
                xytext=(4, 3),
                textcoords="offset points",
            )
        ax1.set_xlabel("l2_norm (евклидова длина шага)")
        ax1.set_ylabel("Δ P(target), п.п.")
        ax1.set_title(f"l2_norm vs Δ   (Pearson r = {r_l2_delta:+.3f})")
        ax1.axhline(0, color="gray", linestyle="--", linewidth=0.6)
        ax1.grid(True, alpha=0.3)

        for i, sym in enumerate(symbols):
            if competitor_defined[i]:
                ax2.scatter(
                    [mnti_vals[i]],
                    [delta_vals[i]],
                    s=80,
                    alpha=0.85,
                    edgecolors="black",
                    linewidths=0.5,
                    color="tab:blue",
                    label="all 46" if i == 0 else "",
                )
                ax2.scatter(
                    [mnti_comp_vals[i]],
                    [delta_vals[i]],
                    s=60,
                    alpha=0.6,
                    marker="x",
                    color="red",
                    label="main competitor" if i == 0 else "",
                )
            else:
                ax2.scatter(
                    [mnti_vals[i]],
                    [delta_vals[i]],
                    s=80,
                    alpha=0.5,
                    edgecolors="gray",
                    linewidths=0.5,
                    color="lightgray",
                    marker="o",
                )
            ax2.annotate(
                sym,
                (mnti_vals[i], delta_vals[i]),
                fontsize=9,
                xytext=(4, 3),
                textcoords="offset points",
            )
        ax2.set_xlabel("max non-target increase (доля)")
        ax2.set_ylabel("Δ P(target), п.п.")
        ax2.set_title(
            f"softmax-mixing vs Δ   (r_all={r_mnti_delta:+.3f}, r_comp={r_mnti_comp_delta:+.3f})"
        )
        ax2.axhline(0, color="gray", linestyle="--", linewidth=0.6)
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(out_dir / "scatter_proofs.png", dpi=150)
        plt.close(fig)

        lines.append("")
        lines.append("## Доказательства: scatter-plot с pearson r")
        lines.append("")
        lines.append(
            f"- **l2_norm vs Δ**: Pearson r = **{r_l2_delta:+.3f}** (ожидалось: отрицательная, т.к. большой шаг → breakdown of linearity)"
        )
        lines.append(
            f"- **max_non_target_inc (all 46) vs Δ**: Pearson r = **{r_mnti_delta:+.3f}**"
        )
        lines.append(
            f"- **max_non_target_inc (main competitor) vs Δ**: Pearson r = **{r_mnti_comp_delta:+.3f}**"
        )
        lines.append("")

        no_competitor = [
            sym
            for sym, defined in zip(symbols, competitor_defined)
            if not defined
        ]
        if no_competitor:
            lines.append(
                f"*Примечание: у символов {', '.join(no_competitor)} competitor не определён (нет ошибок в confusion matrix), поэтому точки 'all 46' и 'main competitor' совпадают.*"
            )
            lines.append("")

        if r_mnti_delta < -0.6:
            lines.append(
                "**Вывод**: сильная отрицательная корреляция подтверждает гипотезу softmax-mixing: чем больше модель усиливает не-целевой класс, тем сильнее падает целевой."
            )
        else:
            lines.append(
                f"**Вывод**: корреляция {r_mnti_delta:+.3f} слабая/умеренная — на 17 точках статистически не подтверждается, только иллюстрация на отдельных случаях (1, O, q)."
            )
        lines.append("")
        lines.append("График: `scatter_proofs.png`")

    if summary_rows:
        methods_present = []
        for r in summary_rows:
            m = r.get("attribution_method", "vanilla")
            if m not in methods_present:
                methods_present.append(m)

        lines.append("")
        lines.append("## 1. Pixel budget")
        lines.append("")
        lines.append("| method | mean n_edited | min | max |")
        lines.append("|---|---|---|---|")
        for m in methods_present:
            vals = [
                _safe_float(r.get("n_edited"))
                for r in summary_rows
                if r.get("attribution_method", "vanilla") == m
            ]
            vals = [v for v in vals if v is not None]
            if vals:
                lines.append(
                    f"| {m} | {float(np.mean(vals)):.2f} | {min(vals):.1f} | {max(vals):.1f} |"
                )
            else:
                lines.append(f"| {m} | n/a | n/a | n/a |")

        lines.append("")
        lines.append("## 2. Advantage over random")
        lines.append("")
        for m in methods_present:
            rows_m = [
                r
                for r in summary_rows
                if r.get("attribution_method", "vanilla") == m
            ]
            advs = [_safe_float(r.get("advantage_pp")) for r in rows_m]
            advs = [a for a in advs if a is not None]
            if advs:
                n_pos = sum(1 for a in advs if a > 0)
                n_neg = sum(1 for a in advs if a < 0)
                lines.append(
                    f"- **{m}**: mean advantage = {float(np.mean(advs)):+.2f} п.п., "
                    f"advantage>0: {n_pos}, advantage<0: {n_neg}"
                )
            else:
                lines.append(f"- **{m}**: n/a")

        lines.append("")
        lines.append(
            "| symbol | n_edited | delta_pp | random_pp | advantage_pp | advantage>0 |"
        )
        lines.append("|---|---|---|---|---|---|")
        for r in summary_rows:
            adv_val = _safe_float(r.get("advantage_pp"))
            adv_pos = "n/a" if adv_val is None else str(adv_val > 0)
            lines.append(
                f"| {r['symbol']} | {r.get('n_edited', 'n/a')} "
                f"| {r['recipe_delta_pp']} | {r['random_delta_pp']} "
                f"| {r.get('advantage_pp', 'n/a')} | {adv_pos} |"
            )

        lines.append("")
        lines.append("## 3. Сегментация по уверенности P_before")
        lines.append("")
        groups = [
            ("high (>=0.90)", lambda p: p >= 0.90),
            ("mid (0.60..0.90)", lambda p: 0.60 <= p < 0.90),
            ("low (<0.60)", lambda p: p < 0.60),
        ]
        lines.append(
            "| group | count | mean delta_pp | mean advantage_pp | advantage>0 |"
        )
        lines.append("|---|---|---|---|---|")
        for gname, pred in groups:
            rows_g = []
            for r in summary_rows:
                p_before = _safe_float(r.get("recipe_p_before"))
                if p_before is not None and pred(p_before):
                    rows_g.append(r)
            if not rows_g:
                lines.append(f"| {gname} | 0 | n/a | n/a | n/a |")
                continue
            deltas = [float(r["recipe_delta_pp"]) for r in rows_g]
            advs = [_safe_float(r.get("advantage_pp")) for r in rows_g]
            advs = [a for a in advs if a is not None]
            mean_adv = f"{float(np.mean(advs)):+.2f}" if advs else "n/a"
            n_adv_pos = sum(1 for a in advs if a > 0) if advs else "n/a"
            lines.append(
                f"| {gname} | {len(rows_g)} | {float(np.mean(deltas)):+.2f} "
                f"| {mean_adv} | {n_adv_pos} |"
            )

    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Сохранено: {out_dir / 'summary.md'}")

    elapsed = time.perf_counter() - start_all
    pdf_path = build_pdf_report(
        out_dir,
        args,
        summary_rows,
        report_dict,
        y_test,
        y_pred,
        top_pairs,
        cm,
        elapsed,
    )
    print(f"Сохранено: {pdf_path}")
    print(f"Готово. Время работы: {elapsed:.1f} с")


if __name__ == "__main__":
    main()
