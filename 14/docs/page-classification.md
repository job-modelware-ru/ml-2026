# Классификация сторон путевого листа

Этап 6 завершён. Worker вызывает `PageClassifier` и `WaybillGrouper` в отдельной локальной команде `classify-pdf`. Она использует действующий PDF-рендерер и возвращает JSON. Публичный API и схемы PostgreSQL сохранены.

## Методы

- **OCR + правила.** EasyOCR с русской и английской моделями анализирует уменьшенную до 1700 пикселей по длинной стороне копию. Правила ищут печатные фразы с заголовками, маркой, регистрационным номером и одометром на лицевой стороне, часами работы, километражем и учётом работы на обороте. Повтор фразы не увеличивает вес. При равном счёте, отсутствии признаков или слабом перевесе возвращается `unknown`. Изображения и OCR обрабатываются локально, распознанный текст в артефакты и логи не записывается.
- **HOG + линейный SVM.** OpenCV строит HOG по всему изображению на белом холсте 192 × 144, сохраняя пропорции. Проверяются grayscale, локальная нормализация CLAHE, бинаризация Otsu и усреднение HOG-блоков grayscale по сетке 5 × 4. Блок HOG 24 × 24, ячейка и шаг 12 × 12, 9 градаций ориентации. Проверяются `C=0.1, 1, 10`. Усреднение уменьшает зависимость от точного положения отдельных линий и ячеек.
- **YOLOv8 Classification.** Возможная альтернатива при расширении корпуса и появлении эталонных примеров неизвестного типа. На текущих пяти train PDF отдельная нейросеть добавит сложность и риск подстройки под бланки, поэтому классификатор Ultralytics пока не обучался.

Тип определяется по изображению. Идентификатор страницы, имя файла, порядковый номер и ручные транскрипции в признаки не входят. Оригинальные страницы сохраняются, преобразования вычисляются в памяти.

## Оценка и интерфейс

Train содержит 30 страниц из пяти групп PDF. Для вариантов HOG каждая группа целиком откладывается по очереди, остальные используются для обучения SVM. Для OCR проверяются фиксированные правила с тремя порогами перевеса. SVM для validation обучается на всём train. Варианты ранжируются по macro F1 на train с учётом разбиения по группам, затем по macro F1 на validation. При равенстве предпочтение отдано HOG с простой предобработкой. Test остаётся закрытым.

`PageClassifier.classify(PageReference, image)` возвращает `PagePrediction` с идентификатором PDF, страницы и её физическим номером от единицы, типом, методом, версией, `decision_score`, временем в миллисекундах и предупреждениями. Для HOG оценка — абсолютное значение необработанного отступа SVM, для OCR — разность весов печатных признаков. Эти величины не являются вероятностями и сравниваются только внутри соответствующего метода. Невалидное изображение, практически пустая страница и оценка ниже порога приводят к `unknown`. Эталонных unknown-страниц нет. Высокий отступ SVM на незнакомом бланке сам по себе не подтверждает его тип.

## Результаты эксперимента

| Метод | Accuracy train | Macro F1 train | Accuracy validation | Macro F1 validation |
|---|---:|---:|---:|---:|
| HOG + SVM без усреднения, grayscale / CLAHE / Otsu | 30/30 | 1,000 | 1/2 | 0,500 |
| **HOG + SVM с усреднением, grayscale, C=0,1** | **30/30** | **1,000** | **2/2** | **1,000** |
| OCR + правила, порог 1 или 2 | 22/30 | 0,818 | 1/2 | 0,500 |

Утверждена конфигурация `hog-gray-pooled-c0.1-v1` с предварительным порогом 0,1383, округлённым по результатам отложенных train-групп. Для `front` и `back` precision, recall и F1 равны 1,000 на обеих выборках. На диагонали матрицы ошибок по 15 правильных предсказаний каждого типа на train и по одному на validation. Остальные ячейки равны нулю. Медианное время полного вызова после декодирования на validation составило **25 мс** на CPU для HOG и **2240 мс** на GPU для EasyOCR. Validation содержит единственный PDF и использовался при выборе варианта. Эталонных unknown-страниц и независимой разметки группировки пока нет.

## Утверждённая модель и восстановление

Модель хранится в `models/page-classification/hog-gray-pooled-c0.1-v1/`. Комплект состоит из OpenCV XML `page-svm.xml` и `metadata.json` с SHA-256, параметрами, seed 20261202, версией OpenCV 4.13.0, версией датасета и контрольными суммами исходных индексов. Модель обучается на 30 оригинальных RGB-страницах пяти train PDF из `waybill-v1`. Метки получены из ручной разметки этапа 4. Для признаков grayscale приводится к холсту 192 × 144 с сохранением пропорций и белыми полями. HOG-блоки 24 × 24 с шагом 12 × 12, ячейкой 12 × 12 и девятью ориентациями усредняются по сетке 5 × 4 в вектор из 720 признаков. Классификатор — линейный C-SVC с C=0,1. Обучение использует один поток OpenCV и порядок строк манифеста.

```powershell
$repo = (Get-Location).Path
$datasets = (Resolve-Path data/datasets).Path
$models = (Resolve-Path models).Path
docker run --rm --network none `
  --mount "type=bind,source=$repo,target=/repo,readonly" `
  --mount "type=bind,source=$datasets,target=/datasets,readonly" `
  --mount "type=bind,source=$models,target=/models" `
  --workdir /repo --entrypoint python waybill-analyzer-ml:stage2 -B `
  -m training.scripts.train_page_classifier --dataset /datasets/waybill-v1 `
  --output /models/page-classification/hog-gray-pooled-c0.1-v1
```

Для нового комплекта используйте свободный каталог. Если в каталоге остался `metadata.json`, команда восстановит недостающий XML после проверки совпадения всех параметров и SHA-256. Существующий XML защищён от перезаписи. Повреждённый комплект можно сохранить отдельно и собрать модель в новом каталоге. В проверенном окружении повторное обучение восстановило XML побайтно и дало одинаковые типы и отступы на validation.

Worker читает комплект из существующего тома моделей по пути `/srv/waybill/models/page-classification/hog-gray-pooled-c0.1-v1`. Для установки в новый том или восстановления недостающего XML можно в той же команде заменить bind-mount `/models` на `--mount "type=volume,source=waybill-analyzer_models,target=/models"`. `--page-model-dir` или `WAYBILL_PAGE_MODEL_DIR` позволяет указать другой локальный комплект.

```powershell
docker compose exec -T worker python -m app.worker classify-pdf --pdf /srv/waybill/documents/input.pdf
```

Загрузчик проверяет SHA-256 XML, версию OpenCV, параметры и размерность модели. Если модель отсутствует или повреждена, команда сохраняет все страницы с типом `unknown`, возвращает статус `missing` или `invalid` и предупреждения V011 в группах. Worker не запускает обучение автоматически.

## Запуск в Docker

```powershell
$repo = (Get-Location).Path
$datasets = (Resolve-Path data/datasets).Path
$experiments = (Resolve-Path data/experiments).Path
docker run --rm --gpus all --network none `
  --mount "type=bind,source=$repo,target=/repo,readonly" `
  --mount "type=bind,source=$datasets,target=/data/datasets,readonly" `
  --mount "type=bind,source=$experiments,target=/data/experiments" `
  --workdir /repo --entrypoint python waybill-analyzer-ml:stage2 -B `
  -m training.scripts.evaluate_page_classification `
  --dataset /data/datasets/waybill-v1 --output /data/experiments/page-classification `
  --ocr-models /data/experiments/page-ocr-cache --ocr-gpu
```

Для нового запуска требуется отдельный выходной каталог. OCR использует локальный кеш официальных весов EasyOCR, загрузка при оценке отключена. Запуск принимает параметры без OCR для повторной проверки HOG. `metrics.json` содержит сравнение методов и параметры выбранного варианта, `classifications.json` — прогнозы, `groups.json` — предложенную группировку, `index.html` — визуальный отчёт. Если выбран SVM, `page-svm.xml` содержит модель, обученную на train. Она загружается через `cv2.ml.SVM_load` в `HogSvm` вместе с версией и `HogFeatures(preprocessing, pool_blocks=...)` из `metrics.json`. Порог передаётся в `PageClassifier`. Изображения, модели и отчёты хранятся локально вне Git.
