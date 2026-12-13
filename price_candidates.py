"""Extract exact candidate spans from buyer messages."""

import re

space = r"[ \u00a0\u202f]"
number = rf"(?:\d{{1,3}}(?:{space}\d{{3}})+|\d+)(?:[.,]\d+)?"
scale = r"(?:тысяч(?:ами|ах|ам|ей|и|а|у)?|тыс\.?|тр|[кk]|миллион(?:ов|а)?|млн\.?|лям(?:ов|а)?|мульт(?:ов|а)?|м)"
currency = r"(?:₽|руб(?:лей|ля|ль)?\.?|р\.?|RUB|USD|EUR|€|\$)"

multi_group = rf"\d{{1,3}}(?:{space}\d{{3}}|\.\d{{3}}){{2,}}"
number_extended = rf"(?:{multi_group}|{number})"
scale_extended = rf"(?:{scale}|тыщ|тыш|тысч|т{space}*\.?|тр\.?|мил\.?|мл\.?|ляма?)"
bp = re.compile(rf"(?<!\d)({number_extended})(?:({space}*{scale_extended})(?![a-zа-яё]))?(?:({space}*{currency})(?![a-zа-яё]))?", re.I)
words = re.compile(r"\b(?:миллион(?:а|ов)?|лям(?:а|ов)?|тысяч(?:а|у|и)?|сто|косарь|двестиписят)\b", re.I)
range_extended = re.compile(rf"(?<!\d){number_extended}{space}*[-–—−/]{space}*{number_extended}(?:{space}*{scale_extended}(?![a-zа-яё]))?", re.I)


def expanded_spans(buyer):
    candidates = set()
    for msg in buyer:
        for m in bp.finditer(msg):
            parts = [m.group(1)]
            if m.group(2):
                parts.append(m.group(2))
            if m.group(3):
                parts.append(m.group(3))
            for length in range(1, len(parts) + 1):
                frag = "".join(parts[:length]).rstrip()
                candidates.update((frag, frag.rstrip(".")))
        candidates.update(m.group() for m in words.finditer(msg))
        candidates.update(m.group().rstrip() for m in range_extended.finditer(msg))
    return candidates


punctuated_units = re.compile(
    rf"(?<!\d){number_extended}{space}*(?:т{space}*\.{space}*(?:руб|р)|тыс\.{space}*(?:руб|р))(?![a-zа-яё])\.?",
    re.I,
)
long_grouped = re.compile(
    rf"(?<!\d)(?:\d{{4,}}{space}\d{{3}}(?:{space}\d{{3}})*|\d+['’]\d{{1,3}}(?:['’]\d{{3}})*)(?!\d)",
)
spoken_scale = r"(?:миллион(?:ов|а)?|млн\.?|мил\.?|лям(?:ов|а)?|м)"
spoken_short = rf"(?:{number_extended}{space}*{spoken_scale}|миллион(?:а|ов)?){space}+\d{{1,3}}(?!\d)"
spoken_compound = re.compile(
    rf"(?<!\d)({spoken_short})(?:{space}*{scale_extended}(?![a-zа-яё]))?",
    re.I,
)
word_number = (
    r"(?:один|одна|одну|два|две|двух|три|тр[её]х|четыре|четыр[её]х|"
    r"пять|пяти|шесть|шести|семь|семи|восемь|восьми|девять|девяти|"
    r"десять|десяти|(?:один|две|три|четыр|пят|шест|сем|восем|девят)надцать|"
    r"двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|"
    r"сто|двести|триста|четыреста|(?:пять|шесть|семь|восемь|девять)сот|тр[её]хсот|"
    r"тысяч(?:а|у|и)?|миллион(?:а|ов)?|лям(?:а|ов)?|косарь|полтинник|полтора|полторы)"
)
spoken_words = re.compile(
    rf"\b({word_number}(?:{space}+{word_number})*)(?:{space}+{currency}(?![а-яёa-z]))?\b",
    re.I,
)
reversed_scale = re.compile(rf"\b(?:тысяч|тыщ|тыс\.?){space}+\d{{1,3}}(?!\d)", re.I)
period_price = re.compile(
    rf"(?<!\d){number_extended}(?:{space}*{scale_extended}(?![а-яёa-z]))?"
    rf"(?:(?:{space}*{currency}{space}*/{space}*(?:мес(?:яц)?|сут(?:ки)?|год))"
    rf"|(?:{space}+(?:в|за){space}+(?:месяц|сутки|день|год)))\b",
    re.I,
)


def improved_spans(buyer, candidates):
    improved = candidates.copy()
    for msg in buyer:
        for pattern in (punctuated_units, long_grouped, spoken_compound, spoken_words, reversed_scale, period_price):
            for match in pattern.finditer(msg):
                frag = match.group().rstrip()
                improved.update((frag, frag.rstrip(".")))
                if pattern in (spoken_words, spoken_compound):
                    improved.add(match.group(1).rstrip())
    return improved


