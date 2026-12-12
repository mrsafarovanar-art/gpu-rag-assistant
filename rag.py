"""Поиск и локальная генерация для каталога видеокарт."""
from pathlib import Path
from dataclasses import dataclass, replace, asdict
from functools import lru_cache
from collections import Counter
import hashlib
import json
import re
import os

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer



ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FRESH = os.environ.get("RAG_FRESH", "0") == "1"
RESULTS = ROOT / Path("rerun" if FRESH else "results")
RESULTS.mkdir(exist_ok=True)
cards = pd.read_csv(DATA / "gpu.csv", dtype={"id": str}).set_index("id")
cards["model"] = cards.model.str.strip().str.replace(r"\s+", " ", regex=True)
cards = cards.rename(columns={"vram_gb": "gb", "bus_bits": "bits",
                              "power_w": "w", "memory_type": "kind"})
assert cards.index.is_unique and cards.model.is_unique
assert not cards.isna().any().any()
assert (cards[["gb", "bits", "w"]] > 0).all().all()
assert cards.source.str.startswith("https://").all()
assert (cards.metric == cards.vendor.map({"NVIDIA": "TGP", "AMD": "TBP"})).all()
@dataclass(frozen=True)
class Config:
    char: bool = False
    hybrid: bool = False
    expand: bool = False
    rerank: bool = False
    k: int = 2
    whole: bool = False
    scoped: bool = False
    focus: bool = False
    detailed: bool = False
    mode: str = "plain"


@dataclass(frozen=True)
class Chunk:
    key: str
    fields: tuple
    text: str


def facts(row):
    return {"gb": f"объём памяти {row.gb} ГБ", "kind": f"тип памяти {row.kind}",
            "bits": f"шина {row.bits} бит", "w": f"мощность {row.metric} {row.w} Вт"}


def make_chunk(key, fields):
    row = cards.loc[key]
    values = facts(row)
    prefix = f"{row.vendor} {row.family} {row.model}"
    body = ", ".join(values[f] for f in fields if f in values)
    return Chunk(key, tuple(fields), prefix + (f" — {body}" if body else ""))


def split_docs(whole):
    groups = [("gb", "kind", "bits", "w")] if whole else [
        ("gb", "kind"), ("bits",), ("w",)]
    return [make_chunk(key, group) for key in cards.index for group in groups]


def tokens(text):
    return re.findall(r"[а-яёa-z0-9]+", text.lower())


class Index:
    """TF-IDF с L2-нормой и дополнительный индекс BM25 на том же корпусе."""

    def __init__(self, whole, char):
        self.docs = split_docs(whole)
        texts = [d.text for d in self.docs]
        kwargs = dict(analyzer="char_wb", ngram_range=(3, 5)) if char else {}
        self.encoder = TfidfVectorizer(**kwargs)
        self.matrix = self.encoder.fit_transform(texts)
        self.counts = [Counter(tokens(t)) for t in texts]
        self.length = np.array([sum(c.values()) for c in self.counts])
        self.norm = 1.5 * (0.25 + 0.75 * self.length / self.length.mean())

    def bm25(self, query):
        n = len(self.docs)
        scores = np.zeros(n)
        for word in sorted(set(tokens(query))):
            tf = np.array([c[word] for c in self.counts])
            df = (tf > 0).sum()
            idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
            scores += idf * tf * 2.5 / (tf + self.norm)
        return scores / max(scores.max(), 1e-9)

    def search(self, query, hybrid):
        vector = self.encoder.transform([query])
        scores = (self.matrix @ vector.T).toarray().ravel()
        return 0.55 * scores + 0.45 * self.bm25(query) if hybrid else scores


get_index = lru_cache(maxsize=4)(Index)




def normalize(text):
    text = text.lower().replace("ё", "е")
    for a, b in [("ртх", "rtx"), ("рх", "rx"), ("хт", "xt"), ("радеон", "radeon"),
                 ("джифорс", "geforce"), ("супер", "super"), ("тиай", "ti")]:
        text = text.replace(a, b)
    return re.sub(r"\s+", " ", text)


def detect_field(text):
    if re.search(r"мощн|потреб|ватт|\bвт\b|tgp|tbp", text):
        return "w"
    if re.search(r"шина|шин[ыеу]|шири|разряд|бит|интерфейс", text):
        return "bits"
    if re.search(r"тип|стандарт|поколен|gddr|разновидност", text):
        return "kind"
    if re.search(r"памят|vram|гб|гигабайт|объем", text):
        return "gb"
    return "name"


def identify(text):
    # Суффикс — часть модели. «Без XT» не меняет базовое название.
    keys = []
    for m in re.finditer(r"(?<!\d)(\d{4})(?!\d)\s*(ti\s*super|super|ti|xtx|xt|gre)?", text):
        key = m[1] + (m[2] or "").replace(" ", "")
        if key in cards.index and key not in keys:
            keys.append(key)
    return keys


def scope(text, keys):
    if keys:
        return keys
    series = re.search(r"\b([4579])(?:000|0)\b", text)
    if series:
        return [k for k in cards.index if k.startswith(series[1])]
    if re.search(r"radeon|amd|\brx\b", text):
        return list(cards.index[cards.vendor == "AMD"])
    if re.search(r"geforce|nvidia|\brtx\b", text):
        return list(cards.index[cards.vendor == "NVIDIA"])
    if re.search(r"в каталоге|из всех|среди всех", text):
        return list(cards.index)
    return []


def expanded_query(text, keys, field):
    terms = {"w": "мощность Вт TGP TBP", "gb": "объём памяти ГБ",
             "kind": "тип памяти", "bits": "шина бит", "name": ""}
    names = " ".join(cards.loc[k, "model"] for k in keys)
    return f"{text} {names} {terms[field]}"


def retrieve(question, cfg):
    idx = get_index(cfg.whole, cfg.char)
    text = normalize(question)
    keys = identify(text)
    field = detect_field(text)
    query = expanded_query(text, keys, field) if cfg.expand else question
    scores = idx.search(query, cfg.hybrid)
    if cfg.rerank:
        # Для небольшого индекса пересортировка охватывает весь корпус.
        for i, d in enumerate(idx.docs):
            scores[i] += 2.0 * (d.key in keys) + 1.2 * (field in d.fields)
    order = np.argsort(-scores, kind="stable")
    ranked = [idx.docs[i] for i in order]
    if cfg.scoped and (targets := scope(text, keys)):
        # По лучшему фрагменту каждого упомянутого продукта или группы.
        docs = [next(d for d in ranked if d.key == k) for k in targets]
    else:
        docs = ranked[:cfg.k]
    if cfg.focus and field != "name":
        docs = [make_chunk(d.key, [field]) if field in d.fields else d for d in docs]
    return docs


import ctypes
from contextlib import contextmanager


@contextmanager
def cpu_backend():
    # Явно передаём пустой список ускорителей, если Metal недоступен.
    import llama_cpp.llama_cpp as lc

    original = lc.llama_model_default_params
    devices = (ctypes.c_void_p * 1)(None)

    def cpu_params():
        params = original()
        params.devices = ctypes.addressof(devices)
        return params

    lc.llama_model_default_params = cpu_params
    try:
        yield
    finally:
        lc.llama_model_default_params = original


MODEL_FILE = "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"
SHA256 = "8ffcf166d3467df1c38991fa6196c8798b7e2bb9101d8fa34f6cd3c186913f14"
URL = ("https://modelscope.cn/models/second-state/"
       "Qwen2.5-1.5B-Instruct-GGUF/resolve/master/" + MODEL_FILE)


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def locate_weights():
    from urllib.request import urlopen
    from shutil import copyfileobj

    local = ROOT / "models" / MODEL_FILE
    paths = [local, Path.home() / "Downloads" / MODEL_FILE]
    if os.getenv("RAG_MODEL"):
        paths = [Path(os.environ["RAG_MODEL"]).expanduser()]
    for path in paths:
        if path.is_file():
            if hash_file(path) != SHA256:
                raise ValueError(f"Контрольная сумма не совпала у {path}")
            return path
    if os.getenv("RAG_MODEL"):
        raise FileNotFoundError(paths[0])
    local.parent.mkdir(exist_ok=True)
    partial = local.with_suffix(".part")
    print("Скачиваю веса Qwen с ModelScope, около 986 МБ.")
    with urlopen(URL, timeout=120) as source, partial.open("wb") as target:
        copyfileobj(source, target)
    if hash_file(partial) != SHA256:
        raise ValueError("Проверьте файл модели по инструкции в README.md")
    partial.replace(local)
    return local


@lru_cache(maxsize=1)
def model():
    from llama_cpp import Llama

    path = locate_weights()
    with cpu_backend():
        return Llama(str(path), n_ctx=2048, n_threads=4, n_threads_batch=4,
                     n_gpu_layers=0, offload_kqv=False, verbose=False, seed=42)


# Журнал результатов хранит ключи запросов и фактический вывод модели.
# Изменение текста, модели или лимита токенов приводит к новому вызову.
CACHE = RESULTS / "calls.jsonl"
REUSE = not FRESH
cache = {}
if REUSE and CACHE.exists():
    for line in CACHE.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        cache[item["key"]] = item["value"]


def complete(prompt, limit=40):
    chat = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    key = hashlib.sha256(f"{SHA256}|{limit}|{chat}".encode()).hexdigest()
    if key not in cache:
        output = model()(chat, max_tokens=limit, temperature=0,
                         stop=["<|im_end|>", "<|endoftext|>", "\n"])
        value = output["choices"][0]["text"].strip()
        cache[key] = value
        with CACHE.open("a", encoding="utf-8") as log:
            log.write(json.dumps(dict(key=key, value=value), ensure_ascii=False) + "\n")
    return cache[key]




def generate(question, docs, detailed=False):
    context = "\n".join(d.text for d in docs)
    instruction = ("Ответь на вопрос кратко, только по данным. "
                   "Если сведений нет, ответь «Нет данных».")
    if detailed:
        instruction += (" Учитывай суффиксы Ti, SUPER, XT, XTX. Если вопрос про число, "
                        "выведи только число и единицу. Для проверки утверждения ответь "
                        "только «Да» или «Нет». При выборе выведи только название карты "
                        "или список через запятую. Не добавляй пояснений.")
    return complete(f"{instruction}\nДанные:\n{context}\nВопрос: {question}\nОтвет:")


def compare_values(question, docs):
    """Табличные подсказки для сравнений. Доступны только найденные поля."""
    text = normalize(question)
    field = detect_field(text)
    if field == "name" or not all(field in d.fields for d in docs):
        return ""
    pairs = [(cards.loc[d.key, "model"], cards.loc[d.key, field]) for d in docs]
    values = [v for _, v in pairs]
    if len(pairs) > 1 and re.search(r"совпада|одинаков|равны ли", text):
        return "Сопоставление значений: " + (" = " if len(set(values)) == 1 else " ≠ ").join(map(str, values))
    # Число извлекается вместе с единицей, чтобы номер модели не стал порогом.
    pattern = {"w": r"(\d+)\s*(?:вт|ватт)", "gb": r"(\d+)\s*(?:гб|гигабайт)",
               "bits": r"(\d+)\s*бит", "kind": r"(gddr\d+x?)"}[field]
    match = re.search(pattern, text)
    if match:
        threshold = match[1].upper() if field == "kind" else int(match[1])
        def relation(value):
            if value == threshold:
                return "="
            if field == "kind":
                return "≠"
            return ">" if value > threshold else "<"
        return "Проверка: " + ", ".join(
            f"{name}: {val} {relation(val)} {threshold}" for name, val in pairs)
    if len(pairs) > 1 and field != "kind":
        low = bool(re.search(r"меньш|узк|миним|ниже|экономич", text))
        ranked = sorted(pairs, key=lambda p: p[1], reverse=not low)
        direction = "возрастанию" if low else "убыванию"
        listing = ", ".join(f"{n} ({v})" for n, v in ranked)
        return f"По {direction}: {listing}"
    return ""


def directed_answer(question, docs, detailed):
    hint = compare_values(question, docs)
    if not hint:
        return generate(question, docs, detailed)
    text = normalize(question)
    if re.search(r"\bли\b|\bу\b.+\d+\s*(?:вт|гб|бит|ватт)|\bу\b.+gddr", text) and len(docs) <= 2:
        form = "Ответь строго Да или Нет. Знак ≠ значит, что значения разные."
    elif hint.startswith("По "):
        form = "Назови только модель на первом месте в отсортированном списке."
    else:
        form = "Перечисли все подходящие модели через запятую. Укажи только модели."
    context = "\n".join(d.text for d in docs)
    prompt = f"{form}\n{context}\n{hint}\nВопрос: {question}\nОтвет:"
    return complete(prompt)


def select_rows(question, docs):
    """Фильтр и экстремумы только по данным из контекста."""
    text = normalize(question)
    field = detect_field(text)
    if len(docs) < 2 or field == "name" or not all(field in d.fields for d in docs):
        return None
    if re.search(r"совпада|одинаков|равны ли|на сколько|насколько|разниц", text):
        return None
    values = np.array([cards.loc[d.key, field] for d in docs])
    low = bool(re.search(r"меньш|узк|миним|ниже|экономич|меньше всего", text))
    high = bool(re.search(r"больш|шире|максим|выше|мощнее|широк", text))
    pattern = {"w": r"(\d+)\s*(?:вт|ватт)", "gb": r"(\d+)\s*(?:гб|гигабайт)",
               "bits": r"(\d+)\s*бит", "kind": r"(gddr\d+x?)"}[field]
    match = re.search(pattern, text)
    if match:
        threshold = match[1].upper() if field == "kind" else int(match[1])
        if re.search(r"не менее|не меньше|от \d", text):
            mask = values >= threshold
        elif re.search(r"не более|не больше|до \d", text):
            mask = values <= threshold
        elif low:
            mask = values < threshold
        elif high:
            mask = values > threshold
        else:
            mask = values == threshold
    elif (low or high) and field != "kind":
        mask = values == (values.min() if low else values.max())
    else:
        return None
    return [d for d, keep in zip(docs, mask) if keep]


def filtered_answer(question, docs, detailed):
    selected = select_rows(question, docs)
    if selected is None:
        return directed_answer(question, docs, detailed)
    rows = "\n".join(d.text for d in selected) or "Совпадений нет"
    return complete(
        "Ответь по результату отбора. Перечисли названия всех моделей из результата "
        "через запятую, без пояснений. Если список пуст, напиши «Нет совпадений».\n"
        f"Запрос: {question}\nРезультат отбора:\n{rows}\nОтвет:"
    )


def counted_answer(question, docs, detailed):
    selected = select_rows(question, docs)
    if not selected:
        return filtered_answer(question, docs, detailed)
    rows = "\n".join(f"{i}. {d.text}" for i, d in enumerate(selected, 1))
    return complete(
        f"Вопрос: {question}\nОтфильтрованные строки:\n{rows}\n"
        f"В выборке моделей: {len(selected)}. Перепиши название каждой видеокарты "
        "из отфильтрованных строк. Сохрани XT, XTX, Ti и SUPER. "
        "Дай только названия через запятую в одной строке.\nОтвет:"
    )


def concise_answer(question, docs, detailed):
    selected = select_rows(question, docs)
    if not selected:
        return filtered_answer(question, docs, detailed)
    rows = "\n".join(d.text for d in selected)
    return complete(
        f"Вопрос: {question}\nВ таблице ниже остались только подходящие карты.\n"
        f"{rows}\nУкажи только модели из таблицы, без характеристик и пояснений. "
        "Если моделей несколько, напиши все через запятую.\nОтвет:"
    )


def verified_answer(question, docs, detailed):
    """Проверяем названия по отобранным строкам, не обращаясь к эталонам."""
    first = filtered_answer(question, docs, detailed)
    rows = select_rows(question, docs)
    if not rows:
        return first
    expected = {d.key for d in rows}
    if set(identify(normalize(first))) == expected:
        return first
    # Второй проход получает только отобранные строки без отвлекающих кандидатов.
    table = "\n".join(d.text for d in rows)
    return complete(
        "Извлеки названия видеокарт из каждой строки. Удали характеристики. "
        "Сохрани все суффиксы моделей. Ответ в одну строку через запятую.\n"
        f"{table}\nНазвания:"
    )


def ask(question, config):
    docs = retrieve(question, config)
    generator = {"plain": generate, "compare": directed_answer, "filter": filtered_answer,
                 "count": counted_answer, "concise": concise_answer,
                 "verified": verified_answer}
    answer = generator[config.mode](question, docs, config.detailed)
    return docs, answer


def predict(question, config):
    """Публичный вызов. Для неизвестных номеров моделей не подбираем похожие."""
    text = normalize(question.strip())
    codes = re.findall(r"(?<!\d)(\d{4})(?!\d)\s*(ti\s*super|super|ti|xtx|xt|gre)?", text)
    unknown = [n + suffix.replace(" ", "") for n, suffix in codes
               if not n.endswith("000") and n + suffix.replace(" ", "") not in cards.index]
    unsupported = re.search(r"цена|цену|сколько стоит|стоимост|рубл|fps|частот|длин[ау]|размеры|блок[а]? питания", text)
    no_target = not scope(text, identify(text)) and detect_field(text) == "name"
    if unknown or not text or no_target or unsupported:
        return {"answer": "Нет данных", "chunks": [], "sources": []}
    docs, answer = ask(question, config)
    urls = [cards.loc[d.key, "source"] for d in docs]
    urls += [cards.loc[d.key, "bus_source"] for d in docs if "bits" in d.fields]
    sources = list(dict.fromkeys(urls))
    return {"answer": answer, "chunks": [d.text for d in docs], "sources": sources}


base = Config()
wide_combo = Config(hybrid=True, expand=True, rerank=True, whole=True, scoped=True)
focused = Config(rerank=True, scoped=True, focus=True, detailed=True)
configs = {
    "base": base,
    "char": replace(base, char=True),
    "hybrid": replace(base, hybrid=True),
    "wide": replace(base, k=4),
    "whole": replace(base, whole=True),
    "expand": replace(base, expand=True),
    "rerank": replace(base, rerank=True),
    "scoped": replace(base, scoped=True),
    "focus": replace(base, focus=True),
    "prompt": replace(base, detailed=True),
    "combo": wide_combo,
    "combo_short": replace(wide_combo, focus=True),
    "focus_combo": replace(wide_combo, focus=True, detailed=True),
    "combo_simple": Config(rerank=True, scoped=True, detailed=True),
    "compact": focused,
    "table": replace(focused, mode="compare"),
    "filtered": replace(focused, mode="filter"),
    "count": replace(focused, mode="count"),
    "concise": replace(focused, mode="concise"),
    "verified": replace(focused, mode="verified"),
}

labels = {
    "base": "Базовая версия",
    "char": "Символьные векторы",
    "hybrid": "Гибрид с BM25",
    "wide": "Четыре фрагмента",
    "whole": "Карточка целиком",
    "expand": "Расширение запроса",
    "rerank": "Пересортировка",
    "scoped": "Группировка по моделям",
    "focus": "Сжатие контекста",
    "prompt": "Инструкция о формате",
    "combo": "Гибрид и полные карточки",
    "combo_short": "Гибрид и сжатие",
    "focus_combo": "Гибрид, сжатие и инструкция",
    "combo_simple": "Группировка после пересортировки",
    "compact": "Короткий контекст и инструкция",
    "table": "Сортировка и сравнение",
    "filtered": "Отбор строк по условию",
    "count": "Отбор и число строк",
    "concise": "Отбор и короткий запрос",
    "verified": "Проверка названий и повтор",
}
