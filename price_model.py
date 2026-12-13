"""Fit and evaluate a sparse price-candidate classifier using NumPy."""

import csv
import hashlib
import io
import json
import math
import re
import zipfile
from collections import Counter, defaultdict
from zlib import crc32

import numpy as np

from price_candidates import expanded_spans, improved_spans


VERTICALS = ("Goods", "Transport", "Realty", "Services")
DIMENSIONS = 1 << 19
NONE = "NONE"
WORD = re.compile(r"[а-яёa-z]+|\d+|[^\s\w]", re.I)
CUES = {
    "buy": r"забер|возьм|купл|покуп|приобр|готов|выкуп|забир",
    "propose": r"отдад|отда[мёе]|продад|прода[её]|предлаг|уступ|договор|соглас|рассмотр",
    "funds": r"бюджет|на рук|в наличии|располага|налич|денег|могу|максимум|потолок|устро",
    "delivery": r"достав|пересыл|почт|авитодост|самовывоз|сдэк",
    "trade": r"обмен|доплат|поменя|трейд",
    "discount": r"скидк|сброс|сниз|подвин|вычест|дешевле|разниц",
    "cost": r"стоимост|сколько|цен[ауе]|дорого|обойд",
    "measurement": r"размер|длин|ширин|высот|метр|сантим|площад|этаж|объ[её]м|вес|пробег",
    "time": r"лет|год|недел|месяц|сегодн|завтра|минут|час|числ[ао]",
    "service": r"работ|оплат|заказ|материал|смет|услуг",
}
CUES = {key: re.compile(value, re.I) for key, value in CUES.items()}


def load(source, name):
    def read_rows(stream):
        reader = csv.DictReader(stream)
        expected = {"chat_id", "vertical", "payload"} | ({"target"} if name != "test" else set())
        if set(reader.fieldnames or ()) != expected:
            raise ValueError(f"{name}.csv has unexpected columns: {reader.fieldnames}.")
        return [
            (row["chat_id"], row["vertical"], json.loads(row["payload"]), row.get("target"))
            for row in reader
        ]

    if source.is_dir():
        with (source / f"{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
            return read_rows(stream)
    with zipfile.ZipFile(source) as archive, archive.open(f"{name}.csv") as raw:
        with io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as stream:
            return read_rows(stream)


def dialogue_key(row):
    _, vertical, messages, _ = row
    content = json.dumps([(m["side"], m["text"]) for m in messages], ensure_ascii=False)
    return hashlib.blake2b(f"{vertical}\0{content}".encode(), digest_size=16).digest()


def prepare_training(train, val):
    groups = defaultdict(list)
    ids = {}
    for row in [*train, *val]:
        chat_id, vertical, _, target = row
        if not chat_id or vertical not in VERTICALS or not target:
            raise ValueError("A labeled row has a blank ID, blank target or unknown vertical.")
        key = dialogue_key(row)
        if ids.setdefault(chat_id, key) != key:
            raise ValueError(f"Chat ID {chat_id!r} refers to different dialogues.")
        groups[key].append(row)
    compatible = [rows for _, rows in sorted(groups.items()) if len({row[3] for row in rows}) == 1]
    return [rows[0] for rows in compatible], {
        "input_rows": len(train) + len(val),
        "unique_dialogue_groups": len(groups),
        "conflicting_groups_excluded": len(groups) - len(compatible),
        "duplicate_rows_removed": len(train) + len(val) - len(groups),
        "labeled_chats_used": len(compatible),
    }


def tokens(text):
    return ["N" if part.isdecimal() else part for part in WORD.findall(text.lower().replace("ё", "е"))]


def shape(text):
    return re.sub(r"\d+", "N", text.lower().replace("\u00a0", " ").replace("\u202f", " "))


def amount_hint(candidate):
    text = candidate.lower()
    match = re.search(r"\d+(?:(?:[.,'’]|[ \u00a0\u202f]+(?=\d{3}\b))\d+)*", text)
    if not match:
        return 0
    raw = re.sub(r"[ '’\u00a0\u202f]", "", match.group())
    if raw.count(".") > 1:
        raw = raw.replace(".", "")
    value = float(raw.replace(",", "."))
    suffix = text[match.end():].strip()
    if re.match(r"м(?:лн|ил)?\b|лям", suffix):
        return value * 1_000_000
    if re.match(r"(?:[ктk](?:\W|р|$)|тыс|тыщ)", suffix):
        return value * 1_000
    return value


def add_tokens(features, label, words, bigrams=True):
    features.update(f"{label}:{word}" for word in words)
    if bigrams:
        features.update(f"{label}2:{a} {b}" for a, b in zip(words, words[1:]))


def add_cues(features, label, text):
    features.update(f"{label}:{cue}" for cue, expression in CUES.items() if expression.search(text))


def add_context(features, messages, index, left, right, vertical):
    left_words = tokens(left[-140:])
    right_words = tokens(right[:140])
    add_tokens(features, "l", left_words[-7:])
    add_tokens(features, "r", right_words[:7])
    for width in range(1, 4):
        if len(left_words) >= width:
            features.add(f"end{width}:" + " ".join(left_words[-width:]))
        if len(right_words) >= width:
            features.add(f"start{width}:" + " ".join(right_words[:width]))
    if left_words:
        features.add(f"{vertical}:end:{left_words[-1]}")
        features.add("boundary:" + left_words[-1] + " " + (right_words[0] if right_words else "END"))
    if right_words:
        features.add(f"{vertical}:start:{right_words[0]}")
    add_cues(features, "left", left[-100:])
    add_cues(features, "right", right[:100])
    add_cues(features, f"{vertical}:message", left[-150:] + " " + right[:150])
    for offset, label in ((-1, "prev"), (1, "next")):
        neighbor_idx = index + offset
        if 0 <= neighbor_idx < len(messages):
            neighbor = messages[neighbor_idx]
            role = "seller" if neighbor["side"] else "buyer"
            words = tokens(neighbor["text"][:280])
            add_tokens(features, f"{label}_{role}", words[:9], False)
            add_cues(features, f"{label}_{role}", neighbor["text"][:400])


def candidate_occurrences(messages):
    by_candidate = defaultdict(list)
    for index, message in enumerate(messages):
        if message["side"]:
            continue
        text = message["text"]
        for candidate in improved_spans([text], expanded_spans([text])):
            matches = list(re.finditer(re.escape(candidate), text))
            for match in matches:
                # Avoid using a match inside another digit group as its context.
                a, b = match.span()
                if a and text[a - 1].isdigit() and candidate[0].isdigit():
                    continue
                if b < len(text) and text[b].isdigit() and candidate[-1].isdigit():
                    continue
                by_candidate[candidate].append((index, a, b))
    return by_candidate


def candidate_features(messages, vertical):
    by_candidate = candidate_occurrences(messages)
    amounts = {c: amount_hint(c) for c in by_candidate}
    maximum = max(amounts.values(), default=0)
    seller_text = "\n".join(m["text"] for m in messages if m["side"])
    buyer_indexes = [index for index, m in enumerate(messages) if not m["side"]]
    for candidate in sorted(by_candidate):
        occurrences = by_candidate[candidate]
        pattern = shape(candidate)
        value = amounts[candidate]
        size = min(9, max(0, math.floor(math.log10(value)))) if value else -1
        digits = sum(c.isdigit() for c in candidate)
        features = {
            "bias", f"vertical:{vertical}", f"shape:{pattern}", f"{vertical}:shape:{pattern}",
            f"digit-count:{min(digits, 9)}", f"{vertical}:digit-count:{min(digits, 9)}",
            f"magnitude:{size}", f"{vertical}:magnitude:{size}", f"occ:{min(len(occurrences), 4)}",
            f"total:{min(len(by_candidate), 8)}", f"{vertical}:total:{min(len(by_candidate), 8)}",
            f"top-amount:{bool(value and value == maximum)}", f"seller-also:{candidate in seller_text}",
            f"length:{min(len(candidate), 20)}", f"wordcount:{min(len(candidate.split()), 5)}",
            f"clean-round:{value >= 10 and value % (10 ** max(size - 1, 1)) == 0}",
        }
        for decimal in re.findall(r"[.,](\d+)", candidate):
            features.add(f"decimal-len:{len(decimal)}")
        for position in sorted({occurrences[0], occurrences[-1]}):
            index, a, b = position
            text = messages[index]["text"]
            left, right = text[:a], text[b:]
            features.update({
                f"first-buyer:{index == buyer_indexes[0]}",
                f"last-buyer:{index == buyer_indexes[-1]}",
                f"message-length:{min(6, len(text) // 20)}",
                f"bare-sum:{not left.strip() and not right.strip(' .!?🙂')}",
                f"question:{'?' in text or '❓' in text}",
                f"next-char:{shape(right[:1])}",
                f"prev-char:{shape(left[-1:])}",
            })
            add_context(features, messages, index, left, right, vertical)
        yield candidate, features


class SparseRows:
    def __init__(self, rows, feature_builder=candidate_features):
        self.rows = rows
        self.candidates = []
        self.splits = [0]
        self.offsets = [0]
        self.labels = []
        self.sample_weights = []
        columns = []
        for _, vertical, messages, target in rows:
            options = list(feature_builder(messages, vertical))
            for candidate, features in options:
                columns.extend(sorted({crc32(f.encode()) & (DIMENSIONS - 1) for f in features}))
                self.offsets.append(len(columns))
                self.candidates.append(candidate)
                self.labels.append(candidate == target)
                self.sample_weights.append(1 / math.sqrt(len(options)))
            self.splits.append(len(self.candidates))
        self.columns = np.asarray(columns, dtype=np.int32)
        self.labels = np.asarray(self.labels, dtype=np.float64)
        self.sample_weights = np.asarray(self.sample_weights, dtype=np.float64)
        self.offsets = np.asarray(self.offsets, dtype=np.int64)
        self.sample_indices = np.repeat(np.arange(len(self.candidates), dtype=np.int32), np.diff(self.offsets))

    def scores(self, weights):
        if not len(self.columns):
            return np.array([])
        return np.add.reduceat(weights[self.columns], self.offsets[:-1])

    def top_choices(self, weights):
        scores = self.scores(weights)
        choices = []
        for a, b in zip(self.splits, self.splits[1:]):
            if a == b:
                choices.append((NONE, -np.inf))
            else:
                idx = a + int(np.argmax(scores[a:b]))
                choices.append((self.candidates[idx], scores[idx]))
        return choices


def metric(rows, predictions):
    counts = {v: Counter(P=0, T=0, C=0) for v in VERTICALS}
    for (_, vertical, _, target), pred in zip(rows, predictions, strict=True):
        counts[vertical].update(P=pred != NONE, T=target != NONE, C=pred != NONE and pred == target)
    result = {
        vertical: {**count, "f1": 2 * count["C"] / max(1, count["P"] + count["T"])}
        for vertical, count in counts.items()
    }
    return {"macro_f1": sum(v["f1"] for v in result.values()) / len(result), "verticals": result}


def choose_threshold(entries):
    actual = sum(target != NONE for _, _, target in entries)
    ordered = sorted((score, guess == target) for guess, score, target in entries if guess != NONE)
    correct = sum(hit for _, hit in ordered)
    best_f1, threshold = 0.0, float("inf")
    for i, (score, hit) in enumerate(ordered):
        if i == 0 or score != ordered[i - 1][0]:
            f1 = 2 * correct / max(1, actual + len(ordered) - i)
            if f1 > best_f1:
                best_f1, threshold = f1, float(score)
        correct -= hit
    return threshold


def thresholds_for(rows, choices):
    grouped = defaultdict(list)
    for (_, vertical, _, target), (candidate, score) in zip(rows, choices, strict=True):
        grouped[vertical].append((candidate, score, target))
    pooled = choose_threshold([item for group in grouped.values() for item in group])
    thresholds = {}
    for vertical in VERTICALS:
        entries = grouped[vertical]
        threshold = choose_threshold(entries)
        positives = sum(target != NONE for _, _, target in entries)
        strength = positives / (positives + 80)
        thresholds[vertical] = strength * threshold + (1 - strength) * pooled if np.isfinite(threshold) else pooled
    return thresholds


def predictions_for(rows, choices, thresholds):
    return [
        candidate if score >= thresholds[vertical] else NONE
        for (_, vertical, _, _), (candidate, score) in zip(rows, choices, strict=True)
    ]


def fit_sparse_logistic(fit, epochs):
    weights = np.zeros(DIMENSIONS, dtype=np.float64)
    first = np.zeros_like(weights)
    second = np.zeros_like(weights)
    normalizer = fit.sample_weights.sum()
    for epoch in range(1, epochs + 1):
        probability = 1 / (1 + np.exp(-np.clip(fit.scores(weights), -35, 35)))
        residual = (probability - fit.labels) * fit.sample_weights / normalizer
        gradient = np.bincount(fit.columns, weights=residual[fit.sample_indices], minlength=DIMENSIONS)
        gradient += 0.000035 * weights
        first = .9 * first + .1 * gradient
        second = .999 * second + .001 * gradient ** 2
        weights -= .022 * (first / (1 - .9 ** epoch)) / (np.sqrt(second / (1 - .999 ** epoch)) + 1e-8)
        if epoch % 50 == 0 or epoch == epochs:
            print(f"Logistic epoch {epoch}/{epochs}", flush=True)
    return weights
