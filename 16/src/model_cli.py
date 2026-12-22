"""Общие консольные параметры для скриптов проекта."""

import argparse
from pathlib import Path

CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt"
DEFAULT_MODEL = Path(__file__).resolve().parent / "emnist_model.h5"


def build_parser(description=None):
    """Создаёт парсер с общими аргументами командной строки."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "-m",
        "--model",
        default=str(DEFAULT_MODEL),
        help=f"Путь к файлу модели (по умолчанию: {DEFAULT_MODEL.name})",
    )
    return parser


def load_selected_model(args):
    """Загружает модель по пути из аргументов командной строки."""
    model_path = Path(args.model)
    if not model_path.is_file():
        raise SystemExit(f"Ошибка: файл модели не найден: {model_path}")
    from tensorflow.keras.models import load_model

    return load_model(str(model_path))
