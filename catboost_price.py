"""Fit grouped CatBoost ranking on price candidates and score exact matches on val."""

import math
from collections import Counter

import numpy as np
from catboost import Pool
from scipy.sparse import csr_matrix

from price_model import CUES, NONE, VERTICALS, amount_hint, candidate_features


STRUCTURED = (
    "none", "option_count", "message_count", "buyer_message_count", "amount", "amount_rank",
    "candidate_length", "digit_count", "word_count", "shorter_variant_count", "longer_variant_count",
    "has_fraction", "has_letters", "has_currency", "contains_internal_space",
    *(f"section_{vertical}" for vertical in VERTICALS),
    *(f"buyer_cue_{cue}" for cue in CUES),
)


def describe_group(row):
    _, vertical, messages, target = row
    candidates = list(candidate_features(messages, vertical))
    if not candidates:
        return []
    amounts = {name: amount_hint(name) for name, _ in candidates}
    amount_order = sorted(set(amounts.values()))
    buyer = "\n".join(message["text"] for message in messages if not message["side"])
    buyer_count = sum(not message["side"] for message in messages)
    conversation = {
        "option_count": len(candidates),
        "message_count": len(messages),
        "buyer_message_count": buyer_count,
        f"section_{vertical}": 1,
        **{f"buyer_cue_{cue}": 1 for cue, expression in CUES.items() if expression.search(buyer)},
    }
    options = [(NONE, {"none": 1, **conversation}, set(), target == NONE)]
    for candidate, words in candidates:
        others = [name for name, _ in candidates if name != candidate]
        numeric = {
            "amount": math.log10(amounts[candidate] + 1),
            "amount_rank": amount_order.index(amounts[candidate]) / max(1, len(amount_order) - 1),
            "candidate_length": len(candidate),
            "digit_count": sum(char.isdigit() for char in candidate),
            "word_count": len(candidate.split()),
            "shorter_variant_count": sum(candidate.startswith(name) for name in others),
            "longer_variant_count": sum(name.startswith(candidate) for name in others),
            "has_fraction": any(a.isdigit() and b in ".," and c.isdigit() for a, b, c in zip(candidate, candidate[1:], candidate[2:])),
            "has_letters": any(char.isalpha() for char in candidate),
            "has_currency": any(char in "₽$€" for char in candidate),
            "contains_internal_space": any(char.isspace() for char in candidate),
            **conversation,
        }
        options.append((candidate, numeric, words, candidate == target))
    return options


def fit_feature_columns(groups, limit=900, extra_fields=()):
    counts = Counter(feature for group in groups for _, _, words, _ in group for feature in words)
    frequent = sorted(counts, key=lambda feature: (-counts[feature], feature))[:limit]
    return {feature: index for index, feature in enumerate(
        (*STRUCTURED, *extra_fields, *(f"word:{feature}" for feature in frequent)),
    )}


class RankingData:
    def __init__(self, groups, columns, training=False):
        indices, values, offsets = [], [], [0]
        names, ids, labels = [], [], []
        self.splits = [0]
        for group_id, group in enumerate(groups):
            if group and (not training or any(label for _, _, _, label in group)):
                for name, structured, words, label in group:
                    features = [(columns[key], value) for key, value in structured.items() if value]
                    features.extend((columns[key], 1) for word in words if (key := f"word:{word}") in columns)
                    for column, value in sorted(features):
                        indices.append(column)
                        values.append(value)
                    offsets.append(len(indices))
                    names.append(name)
                    ids.append(group_id)
                    labels.append(int(label))
            self.splits.append(len(names))
        matrix = csr_matrix(
            (np.asarray(values, dtype=np.float32), indices, offsets),
            shape=(len(names), len(columns)),
        )
        self.names = names
        self.pool = Pool(matrix, label=labels, group_id=ids)

    def choices(self, scores):
        choices = []
        for start, stop in zip(self.splits, self.splits[1:]):
            if start == stop:
                choices.append((NONE, -np.inf))
            else:
                position = start + 1 + int(np.argmax(scores[start + 1:stop]))
                choices.append((self.names[position], float(scores[position] - scores[start])))
        return choices
