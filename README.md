# Извлечение цены покупки из диалогов Авито

Решение использует Qwen3.5-9B и LoRA в BF16. Для обучения используется русская инструкция `original`, для предсказаний — `procedure`. Обе инструкции зафиксированы в `dataset.py`.

**Подробности решения находятся в [solution.md](solution.md)**

## Подготовка

Команды рассчитаны на Linux, Python 3.11 и одну CUDA-карту с поддержкой BF16. Исходный прогон выполнен на A100. При первом запуске модель и токенизатор загружаются с Hugging Face.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Распакуйте исходные файлы задания в `data/` рядом с кодом.  Другую папку можно указать через `--data-dir`. Исходные CSV хранятся локально.

В исходном окружении также стояли ускоряющие пакеты `flash-linear-attention==0.4.2` и `causal-conv1d==1.7.0`. Их можно установить дополнительно при наличии совместимой сборки CUDA.

## Обучение

Укажите номер доступной карты вместо `0`.

```bash
CUDA_VISIBLE_DEVICES=0 python train.py
```

Скрипт запускает две эпохи с нуля. LoRA использует ранг 16, batch 4 и накопление градиента на 4 батчах. Функция потерь считается только по токенам ответа. Для AdamW задан weight decay 0,001. За первые 3% шагов LR растёт до 0,0001, затем снижается по косинусу до 0,000005. После каждой эпохи выводится validation loss. Итоговый адаптер сохраняется в `runs/two-epochs/adapter`.

## Валидация

```bash
CUDA_VISIBLE_DEVICES=0 python predict.py runs/two-epochs/adapter --split val
```

Скрипт прогоняет полный `val.csv`. Он сохраняет `val_predictions.csv` и выводит макро-F1, F1 каждой категории и exact match. Для каждой категории F1 равен `2 × C / (P + T)`, где `C` — число дословно совпавших цен, `P` — число предсказанных цен, `T` — число эталонных. Макро-F1 усредняет четыре категории с равным весом.

## Получение answer.csv

```bash
CUDA_VISIBLE_DEVICES=0 python predict.py runs/two-epochs/adapter
```

Для проверки с готовыми весами скачайте [adapter.zip](https://github.com/egggel/avito_test_task/releases/download/adapter-v1/adapter.zip) и распакуйте его в корень проекта. Затем выполните `CUDA_VISIBLE_DEVICES=0 python predict.py adapter`. Для локальной оценки этого адаптера добавьте `--split val`.

На тесте в модель передаётся полный диалог. Батчи собираются по длине, а строки ответа записываются в порядке исходного `test.csv`. Файл `answer.csv` содержит колонки `chat_id,target_price`. Для вывода в другое место передайте `--output`.
