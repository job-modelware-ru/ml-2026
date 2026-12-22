"""Оценка модели EMNIST: число параметров, latency и метрики на тесте."""

import time

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
)

from model_cli import CLASSES, build_parser, load_selected_model


def load_test_data():
    """Загружает тестовую выборку EMNIST Balanced в формате (N, 28, 28, 1)."""
    ds_test = tfds.load("emnist/balanced", split="test", as_supervised=True)
    images, labels = [], []
    for image, label in ds_test:
        image = tf.cast(image, tf.float32) / 255.0
        images.append(tf.transpose(image, perm=[1, 0, 2]).numpy())
        labels.append(label.numpy())
    return np.array(images), np.array(labels)


def main():
    args = build_parser("Оценка качества модели на тесте EMNIST").parse_args()
    model = load_selected_model(args)

    total_params = model.count_params()
    print(
        f"Всего параметров модели: {total_params:,} ({total_params / 1e6:.3f}M)"
    )

    x_test, y_test = load_test_data()

    _ = model.predict(x_test[:10], verbose=0)
    start_time = time.perf_counter()
    y_probs = model.predict(x_test, batch_size=256, verbose=0)
    elapsed = time.perf_counter() - start_time
    latency_ms = elapsed / len(x_test) * 1000
    print(
        f"Средняя задержка (Latency) на 1 символ: {latency_ms:.3f} мс "
        f"({1000 / latency_ms:.0f} FPS)"
    )

    y_pred = np.argmax(y_probs, axis=1)

    print("\nОтчет по классификации:")
    print(
        classification_report(
            y_test, y_pred, target_names=list(CLASSES), digits=3
        )
    )

    rng = np.random.default_rng(42)
    boot_acc = []
    for _ in range(1000):
        idx = rng.integers(0, len(y_test), len(y_test))
        boot_acc.append(np.mean(y_pred[idx] == y_test[idx]))
    ci_low, ci_high = np.percentile(boot_acc, [2.5, 97.5])
    accuracy = np.mean(y_pred == y_test)
    print(
        f"Accuracy с 95% ДИ (Bootstrap): {accuracy * 100:.2f}% "
        f"[{ci_low * 100:.2f}%, {ci_high * 100:.2f}%]"
    )

    cm = confusion_matrix(y_test, y_pred)
    cm_no_diag = cm.copy()
    np.fill_diagonal(cm_no_diag, 0)
    top_flat = np.argsort(cm_no_diag.ravel())[::-1][:5]
    top_errors = [np.unravel_index(i, cm.shape) for i in top_flat]

    print("\nТоп-5 самых частых путаниц модели:")
    for true_idx, pred_idx in top_errors:
        print(
            f"Истинный '{CLASSES[true_idx]}' распознан как "
            f"'{CLASSES[pred_idx]}': {cm[true_idx, pred_idx]} раз"
        )

    fig, ax = plt.subplots(figsize=(14, 14))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=list(CLASSES)
    )
    disp.plot(ax=ax, cmap="Blues", colorbar=False, xticks_rotation="vertical")
    ax.set_title(
        "Матрица ошибок (Confusion Matrix) на 47 классах EMNIST", fontsize=16
    )
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.close(fig)
    print("\nМатрица ошибок сохранена в confusion_matrix.png")


if __name__ == "__main__":
    main()
