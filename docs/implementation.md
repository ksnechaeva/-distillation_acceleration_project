# Дистилляция и запуск SMS-классификатора на ESP32-S3

Проект курса «Дистилляция и ускорение моделей». Цель — уместить SMS-классификатор
в ESP32-S3 и измерить, сколько качества стоит такое сжатие.

**[Ноутбук с экспериментом и итоговыми таблицами](../notebooks/02_xlmr_multistudent_pruning.ipynb)**

## Результат

Из XLM-RoBERTa-base дистиллировала CharCNN, убрала часть каналов и квантизовала
модель в INT8. Четыре специализированных студента в финальном сравнении
оказались тяжелее и менее точными, поэтому на плате остался один студент.

Предыдущая модель, которую я прошила и проверила на плате, занимает **42,81 КиБ** с эмбеддингами. На 1 003 SMS Macro-F1
после экспорта — **95,71%**, на **0,77 п.п.** ниже Teacher. На физической
ESP32-S3 N8R2 прошли шесть проверок по логитам ESP‑PPQ. Максимум на 11 замерах
инференса — **8,41 мс**. [Сборка и запуск на плате](../firmware/README.md)

В прогоне от 14 декабря в PyTorch один пруненный студент INT8 получил **95,88% Macro-F1** при размере **31,66 КиБ**. Ансамбль в той же конфигурации получил **82,31%** при **57,16 КиБ**.

## Быстрый старт

Требуется Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
python scripts/download_uci_sms.py
python scripts/train_teacher.py --epochs 8
python scripts/train_student.py --epochs 12 --alpha 0.7 --temperature 4
pytest
```

Для интерактивной работы откройте
[`notebooks/01_distillation_baseline.ipynb`](../notebooks/01_distillation_baseline.ipynb)
в VS Code и выберите kernel `.venv/bin/python`. Модели и training utilities
остаются в `src/`, поэтому notebook содержит эксперимент, а не дублирующую
реализацию.

Основной эксперимент с XLM-RoBERTa Teacher, четырьмя специализированными
Student-моделями, графиками активаций и физическим structured pruning находится
в [`notebooks/02_xlmr_multistudent_pruning.ipynb`](../notebooks/02_xlmr_multistudent_pruning.ipynb).
Первый запуск скачивает примерно 1.1 ГБ весов XLM-RoBERTa-base.
Для этого ноутбука можно выбрать `.venv/bin/python` или зарегистрированное
ядро **Distil Accel XLM-R (.venv)**. На этом Mac `.venv` использует установленный
Python 3.12 из Miniconda с рабочим Expat.

Для прогона с дополнительными SMS подготовь `data/raw/route_extra.tsv` по [инструкции](research.md#дополнительный-train-для-эксперимента-с-маршрутизацией). Для прогона только на UCI выставь `USE_ROUTE_EXTRA = False` в ноутбуке.

Чекпоинты и метрики сохраняются в `artifacts/`. Датасеты и сгенерированные файлы собираются локально.

Для короткой проверки без скачивания датасета:

```bash
python scripts/smoke_test.py
```

## Лимиты проекта

| Метрика | Цель |
|---|---:|
| Student INT8 | ≤ 256 КиБ |
| Дополнительная RAM | ≤ 512 КиБ |
| Latency на физической ESP32-S3 | ≤ 100 мс/SMS |
| Падение macro-F1 к Teacher | ≤ 2 п.п. |
| Phishing/spam recall | измерять обязательно |

Ссылки и аргументация по датасетам и эмулятору находятся в
[`docs/research.md`](research.md).

