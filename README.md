# Иммунный классификатор спама (V-detector)

Курсовая работа по теме «Разработка иммунного алгоритма для обнаружения спама в текстовых сообщениях».  
ФКТиПМ КубГУ, 3 курс, Насонов В.В.

## Структура проекта

- `src/preprocessing.py` — очистка текста, TF-IDF + Truncated SVD, 7 структурных признаков, L2-нормализация
- `src/immune_classifier.py` — реализация алгоритма отрицательного отбора V-detector с тремя стратегиями генерации детекторов
- `src/engine.py` — обёртка `SpamFilter` для обучения и классификации
- `src/main.py` — консольный запуск и загрузка датасета
- `src/gui_app.py` — графический интерфейс на Tkinter
- `src/experiments.py` — проведение экспериментов и сравнение с базовыми алгоритмами (NB, Logistic Regression, Linear SVM)
- `src/plots.py` — построение графиков и схем
- `tests/test_pipeline.py` — модульные тесты
- `data/` — корпус SMS Spam Collection (5574 сообщения)
- `results/metrics.json` — сохранённые метрики экспериментов

## Установка и запуск

```bash
pip install -r requirements.txt
python src/gui_app.py
```

Консольный режим и тесты:

```bash
python src/main.py --message "FREE prize! Txt WIN to 81010"
python src/experiments.py
python -m unittest discover -s tests -v
```

## Датасет

UCI SMS Spam Collection v.1 (Almeida, Gómez Hidalgo, Yamakami, 2011) — 5574 SMS (4827 обычных, 747 спам).
