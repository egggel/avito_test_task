"""CSV input, the extraction prompt, and validation split hygiene."""

import csv
import json
from collections import Counter
from pathlib import Path
from unicodedata import normalize

MODEL_ID = "Qwen/Qwen3.5-9B"
MODEL_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
MAX_LENGTH = 2048
ANSWER_TOKENS = 32

TRAIN_INSTRUCTION = (
    'Найди максимальную цену, за которую покупатель готов купить товар или услугу. В поле side '
    'false означает покупателя, true — продавца. Учитывай только суммы, которые покупатель сам '
    'предложил, назвал своим бюджетом или обозначил как приемлемые, даже если продавец отказался '
    'или не ответил. Цена продавца сама по себе не подходит. Из нескольких подходящих сумм выбери '
    'наибольшую, из диапазона — верхнюю границу. Скидка, стоимость доставки и доплата при обмене '
    'сами по себе не являются ценой покупки. Верни только сумму дословно из сообщения. Сохрани '
    'регистр, внутренние пробелы, валюту и обозначение разрядности. Сохраняй точки в сокращениях, '
    'например «3000 руб.» и «3млн.». Убери слова «за», «до», «максимум», пробелы по краям и '
    'завершающий знак вопроса. Если подходящей суммы нет, верни NONE.'
)

PREDICT_INSTRUCTION = (
    'Определи максимальную сумму, за которую покупатель готов купить товар или услугу. Выполни '
    'следующие проверки про себя и выведи только результат.\n'
    '1. Просмотри реплики покупателя (side=false). Найди предложенные им цены, его бюджет и суммы, '
    'которые он считает приемлемыми. Отказ или молчание продавца не отменяют предложение.\n'
    '2. Отбрось суммы, относящиеся только к скидке, доставке или доплате при обмене. Цена продавца '
    '(side=true) и вопрос о торге сами по себе не подходят. Если покупатель обозначил диапазон, '
    'оставь его верхнюю границу.\n'
    '3. Сравни оставшиеся суммы с учётом разрядности, например «к», «тысяч», «млн». Выбери самую '
    'большую и скопируй её дословно из реплики. Сохрани регистр, внутренние пробелы, валюту и '
    'обозначение разрядности. Убери вводные слова, пробелы по краям и конечный знак вопроса. Если '
    'суммы не осталось, выведи NONE.'
)


def read_split(data_dir, split):
    with (data_dir / f"{split}.csv").open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def input_key(row):
    return row["vertical"], row["payload"]


def dialogue_key(row):
    return tuple(
        (message["side"], " ".join(normalize("NFKC", message["text"]).casefold().split()))
        for message in json.loads(row["payload"])
    )


def training_splits(data_dir):
    train, val = read_split(data_dir, "train"), read_split(data_dir, "val")
    occurrences = Counter(row["chat_id"] for row in train)
    labels = {}
    for row in train:
        labels.setdefault(input_key(row), set()).add(row["target"])

    val_ids = {row["chat_id"] for row in val}
    val_dialogues = {dialogue_key(row) for row in val}
    clean_train = {}
    for row in train:
        if row["chat_id"] in val_ids or dialogue_key(row) in val_dialogues:
            continue
        key = input_key(row)
        if len(labels[key]) == 1:
            clean_train.setdefault((row["chat_id"], *key), row)
    print(
        f"Train: {len(train):,} → {len(clean_train):,} examples "
        f"({sum(n > 1 for n in occurrences.values())} repeated chat IDs). "
        f"Validation: {len(val):,} examples."
    )
    return list(clean_train.values()), val


def prompt_ids(tokenizer, row, budget, *, instruction):
    dialogue = json.loads(row["payload"])
    serialized = json.dumps(dialogue, ensure_ascii=False).replace("<", r"\u003c")

    def render(text):
        return tokenizer.apply_chat_template(
            [
                {"role": "system", "content": instruction},
                {"role": "user", "content": f"Категория: {row['vertical']}\nДиалог:\n{text}"},
            ],
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    full = render(serialized)
    if budget is None or len(full) <= budget:
        return full, False

    # Preserve the system prompt and assistant header when shortening a dialogue.
    dialogue_ids = tokenizer.encode(serialized, add_special_tokens=False)
    keep = max(0, len(dialogue_ids) - (len(full) - budget) - 16)
    while keep:
        head = (keep + 1) // 2
        tail = keep // 2
        shortened = tokenizer.decode(dialogue_ids[:head]) + "\n[…]\n"
        if tail:
            shortened += tokenizer.decode(dialogue_ids[-tail:])
        result = render(shortened)
        if len(result) <= budget:
            return result, True
        keep = max(0, keep - (len(result) - budget) - 8)
    raise ValueError(f"Context budget too small for chat {row['chat_id']}")
