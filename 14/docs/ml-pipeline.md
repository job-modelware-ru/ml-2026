# Конвейер ML

```mermaid
flowchart TD
    PDF[PDF Validation] --> Render[Page Rendering]
    Render --> Crop[Document Crop]
    Crop --> Class[Page Classification]
    Class --> Group[Page Grouping]
    Group --> Detect[YOLOv8 Detection]
    Detect --> Field[Field Crop]
    Field --> OCR[OCR / HTR]
    OCR --> Normalize[Normalization]
    Normalize --> Rules[Validation Engine]
    Rules --> DB[(PostgreSQL)]
    DB --> Review[User Review]
```

Этап 3 охватывает валидацию PDF, подготовку RGB-страниц, необязательную обрезку и метаданные. Геометрия хранится в пикселях с началом в левом верхнем углу оригинального рендера. Классификация присвоит роль страницы, а группировка отдельно свяжет страницы с экземплярами путевых листов. Смежность страниц сама по себе не доказывает такую связь. Модель детекции использует [версионированный набор классов](../app/ml/classes.v1.json).

EasyOCR — базовый движок. Будущий интерфейс распознавания принимает изображение или вырезку, название поля и параметры языка и возвращает исходный текст, OCR confidence, идентификатор и версию движка. Движок HTR сможет реализовать тот же контракт. Геометрия детекции и detection confidence поступают из детектора отдельно. Нормализация и проверки обрабатывают значения с учётом их происхождения.
