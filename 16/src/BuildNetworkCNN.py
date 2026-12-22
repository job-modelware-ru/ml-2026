"""Обучение CNN для распознавания символов EMNIST Balanced (47 классов)."""

import tensorflow as tf
import tensorflow_datasets as tfds
from tensorflow.keras import layers, models


def preprocess(image, label):
    """Нормализует изображение и возвращает его в правильной ориентации."""
    image = tf.cast(image, tf.float32) / 255.0
    image = tf.transpose(image, perm=[1, 0, 2])
    return image, label


def main():
    (ds_train, ds_test), _ = tfds.load(
        "emnist/balanced",
        split=["train", "test"],
        as_supervised=True,
        with_info=True,
    )

    train_ds = (
        ds_train.map(preprocess)
        .shuffle(10000)
        .batch(128)
        .prefetch(tf.data.AUTOTUNE)
    )
    test_ds = ds_test.map(preprocess).batch(128).prefetch(tf.data.AUTOTUNE)

    model = models.Sequential(
        [
            layers.Conv2D(
                64, (3, 3), activation="relu", input_shape=(28, 28, 1)
            ),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(47, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.fit(train_ds, epochs=10, validation_data=test_ds)
    _, test_acc = model.evaluate(test_ds)
    print(f"Test accuracy: {test_acc:.4f}")

    model.save("./emnist_model.h5")


if __name__ == "__main__":
    main()
