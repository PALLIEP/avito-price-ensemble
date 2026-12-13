"""Features derived from exact spans and neighboring offers without changing candidates."""

import re
from collections import defaultdict

from price_candidates import expanded_spans, improved_spans
from price_model import NONE, amount_hint, candidate_features, candidate_occurrences


PURPOSES = {
    "intent": r"забер|возьм|купл|покуп|приобр|соглас|устро|готов|договор|предлаг|отдад|продад",
    "budget": r"бюджет|максимум|потолок|на руках|располага|готов.{0,12}заплат|могу.{0,12}дать",
    "job": r"за работ|за услуг|за всё|за все|под ключ|за заказ|без материал|без доставк",
    "materials": r"материал|комплектующ|запчаст|расходник",
    "shipping": r"достав|пересыл|почт|транспортиров|сдэк",
    "discount": r"скидк|сброс|сниз|подешев|уступ|разниц",
    "exchange": r"обмен|доплат|поменя|трейд",
    "dimensions": r"размер|длин|ширин|высот|метр|сантим|площад|этаж|объ[её]м|вес|пробег",
    "time": r"лет\b|\bгод|недел|месяц|сегодн|завтра|минут|час|числ[ао]",
    "unit_rate": r"(?:за|в)\s+(?:час|день|сутки|месяц|год|метр|штуку)|/\s*(?:час|мес|сут|м²)",
}
PURPOSES = {kind: re.compile(expression, re.I) for kind, expression in PURPOSES.items()}
CLAUSE_BOUNDARY = re.compile(r"[!?;\n]+|\.\s+")
UNIT = re.compile(r"\d[ \u00a0]*(?:[кkтм]\b|тыс|тыщ|тысяч|млн|мил|руб|р\b|₽|€|\$)", re.I)
BASE_FIELDS = (
    "same_start_shorter", "same_start_longer", "same_amount_variant", "has_exposed_unit",
    "repeat_buyer_amount", "earlier_lower_buyer", "earlier_higher_buyer",
    "seller_same_before", "seller_same_after", "earlier_higher_seller", "earlier_lower_seller",
    "direct_offer_after_seller", "contains_line_break",
)
CONTEXT_FIELDS = tuple(f"ctx_{name}" for name in BASE_FIELDS) + tuple(
    f"ctx_{kind}_{side}" for kind in PURPOSES for side in ("left", "right", "any_group")
)


def cue_strength(pattern, text, before):
    matches = list(pattern.finditer(text))
    if not matches:
        return 0
    distance = len(text) - matches[-1].end() if before else matches[0].start()
    return 3 if distance <= 8 else 2 if distance <= 22 else 1


def neighboring_offer_strength(indices, current, previous):
    distances = [abs(current - index) for index in indices if (index < current if previous else index > current)]
    return max(0, 4 - min(distances)) if distances else 0


def offer_contexts(messages, occurrences=None):
    if occurrences is None:
        occurrences = candidate_occurrences(messages)
    if not occurrences:
        return {}
    amounts = {name: amount_hint(name) for name in occurrences}
    buyer_by_amount, seller_by_amount = defaultdict(set), defaultdict(set)
    by_start = defaultdict(set)
    for candidate, spans in occurrences.items():
        for index, start, _ in spans:
            by_start[index, start].add(candidate)
            if amounts[candidate]:
                buyer_by_amount[amounts[candidate]].add(index)
    for index, message in enumerate(messages):
        if message["side"]:
            text = message["text"]
            for candidate in improved_spans([text], expanded_spans([text])):
                amount = amount_hint(candidate)
                if amount:
                    seller_by_amount[amount].add(index)

    descriptions = {}
    for candidate, spans in occurrences.items():
        context = defaultdict(int)
        amount = amounts[candidate]
        for index, start, stop in spans:
            text = messages[index]["text"]
            left = CLAUSE_BOUNDARY.split(text[max(0, start - 65):start])[-1]
            right = CLAUSE_BOUNDARY.split(text[stop:stop + 65])[0]
            variants = by_start[index, start] - {candidate}
            values = {
                "same_start_shorter": min(3, sum(candidate.startswith(other) for other in variants)),
                "same_start_longer": min(3, sum(other.startswith(candidate) for other in variants)),
                "same_amount_variant": bool(amount and any(amounts[other] == amount for other in variants)),
                "has_exposed_unit": bool(UNIT.search(candidate)),
                "repeat_buyer_amount": min(3, max(0, len(buyer_by_amount.get(amount, ())) - 1)),
                "earlier_lower_buyer": bool(amount and any(a < amount and min(indices) < index for a, indices in buyer_by_amount.items())),
                "earlier_higher_buyer": bool(amount and any(a > amount and min(indices) < index for a, indices in buyer_by_amount.items())),
                "seller_same_before": neighboring_offer_strength(seller_by_amount.get(amount, ()), index, True),
                "seller_same_after": neighboring_offer_strength(seller_by_amount.get(amount, ()), index, False),
                "earlier_higher_seller": bool(amount and any(a > amount and min(indices) < index for a, indices in seller_by_amount.items())),
                "earlier_lower_seller": bool(amount and any(a < amount and min(indices) < index for a, indices in seller_by_amount.items())),
                "direct_offer_after_seller": bool(index and messages[index - 1]["side"] and re.search(r"\b(?:за|до)\s*$", left, re.I)),
                "contains_line_break": "\n" in candidate,
            }
            for kind, pattern in PURPOSES.items():
                values[f"{kind}_left"] = cue_strength(pattern, left, before=True)
                values[f"{kind}_right"] = cue_strength(pattern, right, before=False)
            for key, value in values.items():
                if value:
                    context[f"ctx_{key}"] = max(context[f"ctx_{key}"], value)
        descriptions[candidate] = dict(context)
    return descriptions


def enhanced_sparse_features(messages, vertical):
    contexts = offer_contexts(messages)
    for candidate, base_features in candidate_features(messages, vertical):
        signals = {
            f"{name}:{level}"
            for name, strength in contexts[candidate].items()
            for level in range(1, int(strength) + 1)
        }
        yield candidate, base_features | signals | {f"{vertical}:{signal}" for signal in signals}


def summarize_offer_contexts(contexts):
    summary = {}
    for kind in PURPOSES:
        strength = max(max(fields.get(f"ctx_{kind}_left", 0), fields.get(f"ctx_{kind}_right", 0))
                       for fields in contexts.values()) if contexts else 0
        if strength:
            summary[f"ctx_{kind}_any_group"] = strength
    return summary


def enhanced_ranking_group(row):
    from catboost_price import describe_group

    group = describe_group(row)
    if not group:
        return group
    contexts = offer_contexts(row[2])
    summary = summarize_offer_contexts(contexts)
    return [(name, {**structured, **summary, **(contexts[name] if name != NONE else {})}, words, label)
            for name, structured, words, label in group]
