# TinyCharCNN на ESP32-S3

Прошивка запускает пруненный single‑student. ESP‑PPQ квантует свёртки и линейные
слои для ESP32‑S3 (`w8a8`). Таблица `Embedding` хранится во Flash в FP32, а
прошивка преобразует её значения в INT8 входа ESP‑DL. В симуляции используется
профиль N16R8 с 16 МБ Flash, 8 МБ octal PSRAM и одним ядром для инференса.

## Запуск на этом Mac

Из корня проекта выполните:

```bash
bash scripts/run_esp32_sim.sh
```

Скрипт собирает ESP‑IDF, запускает Espressif `esp-emu` и сверяет шесть тестов с
логитами ESP‑PPQ. Успешный прогон заканчивается строкой `SMS_SELFTEST_OK`, лог
сохраняется в `firmware/build/esp-emu.log`. Компилятор и эмулятор установлены
локально в `.tools/`.

Для проверки своего сообщения через UART:

```bash
bash scripts/run_esp32_sim.sh predict 'Can you call me after the meeting?'
```

Ответ `SMS_PRED` содержит `class` (`0` — ham, `1` — spam), два логита и время
эмулятора в микросекундах. Вход кодируется как UTF‑8 с обрезанием до 160 байтов
и дополнением нулями. Для Wokwi выполните `bash scripts/run_esp32_sim.sh build`,
откройте папку `firmware` в VS Code и выберите `Wokwi: Start Simulator` в
установленном расширении Wokwi.

## Переэкспорт после обучения модели

```bash
PYTHONPATH=.tools/esp-export:src .venv/bin/python scripts/export_esp32_student.py \
  --checkpoint artifacts/dedup_with_extra/pruned_single_student.pt
bash scripts/run_esp32_sim.sh
```

Экспорт записывает `student.espdl`, `embedding.bin`, тестовые примеры и
`export_report.json` в `firmware/generated/`. Отчёт сравнивает ESP‑PPQ с Teacher
на 1 003 validation SMS и использует отдельную train-выборку для калибровки.

## Запуск на реальной ESP32-S3 N8R2

Подключи плату к Mac кабелем с передачей данных через разъём **UART/COM**.
Найди новый порт командой `ls /dev/cu.*`.

Из корня проекта с установленным ESP‑IDF в `.tools/` выполни:

```bash
project_dir="$PWD"
export IDF_TOOLS_PATH="$project_dir/.tools/idf"
export IDF_TARGET=esp32s3
export PATH="$project_dir/.tools/esp-build/bin:/opt/miniconda3/bin:$PATH"
export PYTHONPATH="$project_dir/.tools/esp-build${PYTHONPATH:+:$PYTHONPATH}"
source "$project_dir/.tools/esp-idf/export.sh"

cd "$project_dir/firmware"
mkdir -p build-n8r2
sed -e 's/CONFIG_ESPTOOLPY_FLASHSIZE_16MB/CONFIG_ESPTOOLPY_FLASHSIZE_8MB/' \
    -e 's/CONFIG_SPIRAM_MODE_OCT/CONFIG_SPIRAM_MODE_QUAD/' \
    sdkconfig.defaults > build-n8r2/sdkconfig.defaults
idf.py -B build-n8r2 -D SDKCONFIG="$PWD/build-n8r2/sdkconfig" \
    -D SDKCONFIG_DEFAULTS="$PWD/build-n8r2/sdkconfig.defaults" build

PORT=/dev/cu.usbmodem0001  # подставь свой порт
idf.py -B build-n8r2 -p "$PORT" flash
python -m serial.tools.miniterm --echo --eol LF "$PORT" 115200
```

Для сборки нужны файлы в `firmware/generated/` из шага экспорта выше.
После запуска `miniterm` нажми **RESET/EN** и дождись `SMS_SELFTEST_OK` и
`SMS_READY`. Введи одно SMS и нажми Enter. Плата ответит строкой
`SMS_PRED`. Для выхода из терминала нажми **Ctrl+]`.

## Метрики

- `SMS_MODEL` даёт размеры модели ESP‑DL и таблицы эмбеддингов.
- `SMS_HEAP` показывает добавочный пик аллокаций при загрузке и контрольном
  инференсе, отдельно для внутренней памяти и PSRAM. `SMS_STACK` показывает
  минимум свободного стека задачи с момента её старта.
- `idf.py size` показывает статически выделенные секции прошивки.
- `SMS_CASE` и `SMS_PRED` показывают время в микросекундах. Для отчёта берём
  время с реальной платы. В него входят подготовка входа и инференс.
