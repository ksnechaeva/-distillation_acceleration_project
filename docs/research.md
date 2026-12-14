# Выбор данных и эмулятора

## Датасеты

### Baseline: UCI SMS Spam Collection

- Страница: <https://archive.ics.uci.edu/dataset/228/sms+spam+collection>
- 5 574 SMS: 4 827 ham и 747 spam.
- Плюсы: маленький, открытый, стабильный URL, checksum, быстрый цикл.
- Минусы: старый, английский, label `spam` шире понятия phishing; не отражает
  русские финансовые сценарии и temporal drift.

Поэтому этот набор годится для отладки дистилляции, но вывод «детектор
финансового фишинга готов» на нём делать нельзя.

### Более релевантный positive corpus: NCSU SMS Phishing

- Репозиторий: <https://github.com/wspr-ncsu/sms-phishing>
- Связан с исследованием «On SMS Phishing Tactics and Infrastructure».
- Содержит реальные phishing SMS и группировку кампаний; это важно, потому что
  случайный row split способен разнести почти дубликаты одной кампании между
  train/test и завысить качество.

Для следующего этапа: объединять phishing positives с отдельно собранными
benign SMS, дедуплицировать, а split делать по campaign/template, не по строкам.

### Дополнительный train для эксперимента с маршрутизацией

`data/raw/route_extra.tsv` содержит 82 сообщения для варианта `USE_ROUTE_EXTRA`.
В выборке 69 spam/smishing для `semantic` и 13 ham с маршрутом `url` или `numeric`.
Все исходные сообщения UCI участвуют в проверке совпадений по тексту после
нормализации регистра, Unicode и пробелов. Validation берётся из UCI.

- Mishra и Soni (2022), [SMS Phishing Dataset for Machine Learning and Pattern Recognition](https://data.mendeley.com/datasets/f45bkkt8pr/1), CC BY 4.0. Из `Dataset_5971.zip` отобраны 13 ham и 9 spam/smishing. Пробелы нормализованы, метки `spam` и `smishing` сведены к `spam`.
- Agarwal и др. (2025), [Fishing for Smishing](https://github.com/reportsmishing/Smishing-Dataset-IMC25/tree/a6175560b57387199871e51fbef6bc523d2516b4), CC BY 4.0. Из `dataset/final_dataset_output.csv` выбрано по 10 англоязычных сообщений из шести категорий. Сохранены только нормализованный текст и бинарная метка.

Команда воспроизведения из корня проекта после скачивания исходных файлов:

```bash
PYTHONPATH=src .venv/bin/python scripts/prepare_route_extra.py Dataset_5971.zip final_dataset_output.csv
```

### Русский язык

Публичного, проверенного и достаточно крупного корпуса русских финансовых SMS
с подходящей лицензией в baseline не найдено. Синтетические переводы можно
использовать только для augmentation. Нужен отдельный ручной holdout с
зафиксированным provenance и без персональных данных.

## Эмулятор ESP32-S3

### Выбор для старта: Wokwi

- Документация: <https://docs.wokwi.com/guides/esp32>
- Поддерживает ESP32-S3 и удобен для functional CI/smoke-test: загрузка
  прошивки, serial I/O, проверка протокола и memory errors.
- Не использовать его время выполнения как latency физического чипа.

### Альтернатива: Espressif esp-emulator

- Репозиторий: <https://github.com/espressif/esp-emulator>
- Официальный проект Espressif, есть ESP32-S3, GDB и tracing.
- Подходит для локальной низкоуровневой отладки, но требует более тяжёлого
  toolchain/setup.

Практический порядок: Python benchmark → Wokwi functional test → физическая
ESP32-S3-WROOM-1-N16R8 для latency/peak RAM → при необходимости официальный
esp-emulator для GDB/trace.

