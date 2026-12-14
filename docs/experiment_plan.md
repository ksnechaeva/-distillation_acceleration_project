# План воспроизводимого эксперимента

## Этап 0: sanity baseline

1. Один и тот же stratified split с seed=42.
2. Teacher CharCNN и Student TinyCharCNN.
3. Сравнить Student без KD (`alpha=0`) и с KD по сетке:
   `alpha ∈ {0.3, 0.5, 0.7}`, `T ∈ {2, 4, 8}`.
4. Метрики: macro-F1, positive recall, параметры, размер checkpoint.

## Этап 1: сильный teacher

Fine-tune XLM-RoBERTa-base вне микроконтроллера, один раз сохранить logits для
train/validation. Student должен читать эти logits; teacher не нужен на каждом
epoch. Сравнение проводить на том же split.

## Этап 2: оптимизация Student

- channels: 16/32/64;
- embedding: 8/16;
- max length: 96/128/160 bytes;
- global max vs mean и local pooling;
- PTQ INT8, при заметной деградации — QAT;
- structured channel pruning. Неструктурная sparsity без sparse kernels не
  считается ускорением.

## Этап 3: специалисты и router

Проверяем только после single-student baseline:

- rule/router выделяет URL, цифры/телефоны, смешанный алфавит и обфускацию;
- specialist получает только релевантные признаки;
- semantic student обрабатывает остальные случаи;
- измеряется worst-case, а не только средний путь: размер всех загруженных
  моделей, peak RAM и latency при срабатывании нескольких веток.

Гипотеза о block pruning имеет смысл, если удаляются целые каналы/фильтры и
получается меньший dense tensor. Нули внутри dense Conv1D сами по себе на
ESP32-S3 обычно не уменьшают ни Flash, ни latency.

## Защита от утечки

- нормализовать и хэшировать near-duplicates до split;
- группировать phishing по campaign/template/domain;
- держать отдельный temporal/русский holdout;
- fit tokenizer/калибровку INT8 только на train.

