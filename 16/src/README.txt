СИСТЕМА РАСПОЗНАВАНИЯ СИМВОЛОВ EMNIST
======================================

Описание
--------
Проект распознаёт рукописные символы (47 классов EMNIST Balanced: цифры,
заглавные и часть строчных букв) с помощью свёрточной нейросети.
В набор входят обучение модели, графический интерфейс для рисования символов,
оценка качества и пакетное исследование предсказаний модели.

Состав файлов
-------------
BuildNetworkCNN.py  — обучение CNN на EMNIST Balanced и сохранение модели.
main.py             — графический интерфейс (Tkinter): холст, распознавание
                      top-3, превью 28x28 и карта значимости (saliency).
metrics.py          — оценка модели: число параметров, latency, отчёт
                      классификации, доверительный интервал accuracy,
                      частые ошибки и матрица ошибок.
research.py         — пакетное исследование символов: attribution (vanilla
                      gradient / Integrated Gradients), проверка рецепта,
                      карты активаций, минимальные пиксели, отчёты CSV/MD/PDF.
model_cli.py        — общие консольные параметры (-m/--model) и список классов.

Требования
----------
Python 3.10+ и пакеты:
  tensorflow, tensorflow-datasets, numpy, pillow, matplotlib, scikit-learn
Для main.py также нужен Tkinter (входит в стандартную поставку Python).

Запуск
------
Модель по умолчанию ищется в файле emnist_model.h5 рядом со скриптами.
Путь можно указать явно: -m путь/к/модели.h5

Обучение модели:
  python BuildNetworkCNN.py

Графический интерфейс:
  python main.py
  python main.py -m emnist_model.h5

Оценка модели (сохраняет confusion_matrix.png в текущую папку):
  python metrics.py
  python metrics.py -m emnist_model.h5

Пакетное исследование:
  python research.py --out research_out --chars 0,1,5,8,O,I --pairs L:I,O:0
  python research.py --help

Основные параметры research.py:
  --out DIR                 папка результатов (по умолчанию ./research_out)
  --chars CHARS             символы через запятую
  --pairs PAIRS             пары через запятую в формате A:B
  --prob PROB               целевая уверенность для minimal_pixels (0..1 или 1..100)
  --pruning-chars CHARS     для каких символов считать minimal_pixels
  --examples N              число примеров на символ
  --auto                    добавить символы и пары из топ-15 путаниц
  --skip-pruning            не запускать minimal_pixels
  --skip-feature-maps       не сохранять карты активаций
  --attribution-method M    vanilla или ig
  --ig-steps N              число шагов Integrated Gradients
  --recipe-mode MODE        full, red-only или green-only
  --fixed-n-pixels N        ограничить число редактируемых пикселей

Результаты research.py:
  per_class_metrics.csv, confusion_matrix.png, confusion_top_pairs.csv,
  confusion_top_pairs.png, summary.csv, summary.md, report.pdf,
  sharpness_vs_attribution.png, scatter_proofs.png,
  per_class/<символ>/ (sample.png, attribution.png, feature_maps.png,
  report.txt, minimal_pixels.png), pairs/*.txt.

Управление в графическом интерфейсе:
  ЛКМ                   рисование
  ПКМ                   переключение цвета (символ / ластик)
  Analyze               распознать нарисованный символ
  Clear                 очистить холст
  Increase/Decrease radius  изменить толщину кисти
  Runtime recognition   распознавание во время рисования
  Кнопки классов        показать карту значимости для выбранного класса


EMNIST SYMBOL RECOGNITION SYSTEM
================================

Overview
--------
The project recognizes handwritten characters (47 EMNIST Balanced classes:
digits, uppercase letters and some lowercase letters) using a convolutional
neural network. It includes model training, a drawing GUI, model evaluation
and a batch research script for analyzing model predictions.

Files
-----
BuildNetworkCNN.py  — trains the CNN on EMNIST Balanced and saves the model.
main.py             — Tkinter GUI: canvas, top-3 recognition, 28x28 preview
                      and saliency heatmap.
metrics.py          — model evaluation: parameter count, latency, per-class
                      report, accuracy confidence interval, frequent errors
                      and confusion matrix.
research.py         — batch analysis of characters: attribution (vanilla
                      gradient / Integrated Gradients), recipe verification,
                      feature maps, minimal pixels, CSV/MD/PDF reports.
model_cli.py        — shared command-line options (-m/--model) and class list.

Requirements
------------
Python 3.10+ and packages:
  tensorflow, tensorflow-datasets, numpy, pillow, matplotlib, scikit-learn
main.py also requires Tkinter (bundled with standard Python).

Usage
-----
By default the model is loaded from emnist_model.h5 next to the scripts.
A custom path can be passed with -m path/to/model.h5

Train the model:
  python BuildNetworkCNN.py

Run the GUI:
  python main.py
  python main.py -m emnist_model.h5

Evaluate the model (writes confusion_matrix.png to the current directory):
  python metrics.py
  python metrics.py -m emnist_model.h5

Run batch research:
  python research.py --out research_out --chars 0,1,5,8,O,I --pairs L:I,O:0
  python research.py --help

Main options of research.py:
  --out DIR                 output directory (default: ./research_out)
  --chars CHARS             comma-separated characters
  --pairs PAIRS             comma-separated pairs in A:B format
  --prob PROB               target confidence for minimal_pixels (0..1 or 1..100)
  --pruning-chars CHARS     characters for minimal_pixels
  --examples N              number of examples per character
  --auto                    add characters and pairs from top-15 confusions
  --skip-pruning            skip minimal_pixels
  --skip-feature-maps       skip saving convolution feature maps
  --attribution-method M    vanilla or ig
  --ig-steps N              number of Integrated Gradients steps
  --recipe-mode MODE        full, red-only or green-only
  --fixed-n-pixels N        limit the number of edited pixels

research.py outputs:
  per_class_metrics.csv, confusion_matrix.png, confusion_top_pairs.csv,
  confusion_top_pairs.png, summary.csv, summary.md, report.pdf,
  sharpness_vs_attribution.png, scatter_proofs.png,
  per_class/<symbol>/ (sample.png, attribution.png, feature_maps.png,
  report.txt, minimal_pixels.png), pairs/*.txt.

GUI controls:
  Left mouse button         draw
  Right mouse button        switch color (symbol / eraser)
  Analyze                   recognize the drawn character
  Clear                     clear the canvas
  Increase/Decrease radius  change brush size
  Runtime recognition       recognize while drawing
  Class buttons             show saliency map for the selected class
