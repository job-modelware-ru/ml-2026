# Сравнение готовых OCR и HTR

Эксперимент использует 150 эталонных кропов Train, 10 Validation и 369 сохранённых YOLO-кропов с отступами 4%/8%. Для каждого кропа оцениваются исходный RGB и H3. Test закрыт. Детекции и разметка используются в режиме чтения. Сопоставление по классу и IoU ≥ 0,50 выполняется для расчёта метрик YOLO. Сами движки получают только изображение.

## Интерфейс адаптера

Экспериментальный протокол `TextRecognizer` в `training/scripts/pretrained_ocr_comparison.py` принимает один RGB-кроп и возвращает исходный текст, статус и необязательную оценку движка. Фабрика загружает один адаптер по имени. Время вызова и потребление ресурсов измеряются вокруг адаптера. Препроцессинг вынесен перед вызовом. Детектор, нормализатор, Resolver и Worker не зависят от экспериментальной фабрики.

После согласования конфигурация сможет указывать `engine`, `model_path`, `model_revision`, `device` и `preprocessing`. Для интеграции адаптер должен возвращать явный статус при отсутствии весов, отсутствии текста и сбое инференса. Сырые оценки хранятся вместе с типом оценки и моделью. По ним нельзя напрямую сравнивать ответы разных библиотек. Связь со страницей и детекцией сохраняет существующий контракт. [Контракт TextRecognizer](text-recognition.md)

## Воспроизведение

1. Соберите CPU-образ командой `docker build -t waybill-analyzer-paddle:comparison deploy/ocr-comparison`. Он содержит один OpenCV headless. Для GPU используйте существующий `waybill-analyzer-htr:research`.
2. Скачайте публичные веса фиксированных ревизий из карточек ниже в игнорируемый локальный каталог моделей. Сверьте SHA-256 весов с опубликованными. Для Kansallisarkisto используйте существующий том, а для EasyOCR каталог с `craft_mlt_25k.pth` и `cyrillic_g2.pth`. Подготовьте пустой каталог вывода для нового прогона.
3. Монтируйте `app/` и `training/` в `/workspace` на чтение, рабочий каталог контейнера `/workspace`, результаты в `/output` с записью. Во всех командах используйте `--network none`. Для GPU задайте `--gpus all`, `HF_HUB_OFFLINE=1` и `TRANSFORMERS_OFFLINE=1`. Для TrOCR дополнительно задайте `TORCH_DISABLE_NATIVE_JIT=1`. Это обход вызова Triton, который в текущем образе требует отсутствующий C-компилятор. Для Paddle установите `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4` и `OPENBLAS_NUM_THREADS=1`.
4. В исследовательском HTR-образе смонтируйте существующий `ocr-baseline` на чтение как `/baseline` и выполните `python -m training.scripts.pretrained_ocr_comparison prepare`.
5. Запустите отдельный контейнер на каждый движок с `python -m training.scripts.pretrained_ocr_comparison run <engine>`. `eslav` и `cyrillic` используют CPU-образ и локальные директории моделей в `/models`. `trocr`, `kansallisarkisto` и `easyocr` используют GPU-образ, а в `/models` монтируется соответствующий комплект. В частности Kansallisarkisto ожидает `text-recognition/waybill-htr-v1` внутри тома.
6. Выполните `python -m training.scripts.pretrained_ocr_comparison report` в HTR-образе. `index.html` и `summary.json` остаются в `data/experiments/pretrained-ocr-comparison/`.

## Модели

| Движок | Ревизия или конфигурация | Лицензия |
|---|---|---|
| [PP-OCRv5 East Slavic](https://huggingface.co/PaddlePaddle/eslav_PP-OCRv5_mobile_rec) | `7553801264d3379d8d2e854971989e5e26c22e03` | Apache-2.0 |
| [PP-OCRv5 Cyrillic](https://huggingface.co/PaddlePaddle/cyrillic_PP-OCRv5_mobile_rec) | `712d2d65556ccc1ea7b5d2bb232b018838b6a3ab` | Apache-2.0 |
| [Cyrillic TrOCR](https://huggingface.co/cyrillic-trocr/trocr-handwritten-cyrillic) | `f3b3bd2a68767c71fc1c8e8c9915a4a43761fc01`, FP16, 4 луча | MIT в карточке. Лицензия [промежуточного checkpoint](https://huggingface.co/kazars24/trocr-base-handwritten-ru/tree/5342fbb29ec56eb677f553738c2fcc2befd6b0ab) не подтверждена |
| [Kansallisarkisto HTR](https://huggingface.co/Kansallisarkisto/cyrillic-large-handwritten) | `e2f188dd4269b51fd3b4f0dfaccd0d2e39fd103f`, FP16, greedy | Apache-2.0 |
| [EasyOCR](https://github.com/JaidedAI/EasyOCR) | 1.7.2, `ru` и `en`, `cyrillic_g2`, без ограничения алфавита | Apache-2.0 у проекта |

Ансамбль сравнивает значения, которые штатный нормализатор принял. Две модели PaddleOCR относятся к одному семейству голосов. При равенстве лидеров или единственном семействе ансамбль воздерживается. Эталоны и оценки уверенности в голосовании не используются. Задержка одиночного движка измеряется отдельно от времени загрузки. У ансамбля время исполнения и пиковая память совместного запуска не измеряются.

PaddleOCR 3.3.3, PaddleX 3.3.13 и PaddlePaddle 3.3.1 проверяются в отдельном CPU-образе. Официальный CUDA-индекс не ответил из среды эксперимента. Для массивов изображений используется только OpenCV headless. Dockerfile адаптирует проверку имени пакета в PaddleX. Адаптация относится к сборке для сравнения и не подтверждает работу остальных функций PaddleOCR с этим OpenCV. Время инференса зависит от устройства и фоновой нагрузки. Связанные файлы `paddle-environment.txt` и `htr-environment.txt` содержат фактически установленные версии.

## Контрольная точка

Все пять движков обработали по 1 058 изображений в четырёх вариантах, без сбоев инференса. На YOLO H3 по Train у Kansallisarkisto 78 из 135 точных нормализованных значений, у ансамбля 47 из 135. На Validation у Kansallisarkisto, East Slavic и ансамбля совпало 2 из 7 значений. По символьной ошибке на том же входе Kansallisarkisto впереди с CER 52,1%. В Validation один PDF, поэтому результат предварительный.

У Cyrillic на YOLO H3 совпало 6 из 15 нормализованных госномеров Train и 0 из 1 в Validation. Это кандидат на отдельную проверку класса. У всех движков совпадений по ФИО на YOLO H3 нет. Заполненных примеров пробега и обоих показаний спидометра в Validation нет. На Train для этих классов лидировал Kansallisarkisto или делил первое место.

На YOLO H3 по Train согласование повысило точность среди выданных нормализованных ответов с 78/115 до 47/56 по сравнению с Kansallisarkisto. Всего оно сохранило меньше верных полей. Среди трёх пустых полей Validation ложных нормализованных ответов ансамбля не было. Он выдал текст на двух детекциях без эталонной пары. Рабочий движок и Resolver фиксируются до согласования результатов.
