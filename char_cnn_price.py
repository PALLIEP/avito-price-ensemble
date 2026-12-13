"""Train a dialogue-level character CNN for exact price extraction from scratch."""

import math
import random

import numpy as np
import torch
from torch import nn

from offer_context import CONTEXT_FIELDS, offer_contexts, summarize_offer_contexts
from price_model import CUES, NONE, VERTICALS, amount_hint, candidate_occurrences


ALPHABET = " abcdefghijklmnopqrstuvwxyzабвгдеёжзийклмнопрстуфхцчшщъыьэюя0123456789.,!?-–—()[]{}:/+₽$€%↵"
CHAR_IDS = {char: index for index, char in enumerate(dict.fromkeys(ALPHABET), 2)}
TEXT_LENGTH = 192
FEATURE_COUNT = len(VERTICALS) + 10 + 3 * len(CUES)


def cue_flags(text):
    return [pattern.search(text) is not None for pattern in CUES.values()]


def encode(text):
    codes = [CHAR_IDS.get(char, 1) for char in text.lower().replace("\n", "↵")[:TEXT_LENGTH]]
    return codes + [0] * (TEXT_LENGTH - len(codes))


def make_example(row, training=False, with_offer_context=False):
    _, vertical, messages, target = row
    by_candidate = candidate_occurrences(messages)
    if not by_candidate or (training and target != NONE and target not in by_candidate):
        return None
    names = sorted(by_candidate)
    amounts = {candidate: amount_hint(candidate) for candidate in names}
    largest = max(amounts.values(), default=0)
    seller = "\n".join(message["text"] for message in messages if message["side"])
    section = [vertical == value for value in VERTICALS]
    offer_features = offer_contexts(messages, by_candidate) if with_offer_context else {}
    summary = summarize_offer_contexts(offer_features) if with_offer_context else {}
    contexts, features = [], []
    for candidate in names:
        spans = by_candidate[candidate]
        index, start, end = spans[0]
        text = messages[index]["text"]
        left, right = text[:start], text[end:]
        near = [(messages[i]["side"], messages[i]["text"])
                for i in (index - 1, index + 1) if 0 <= i < len(messages)]
        neighbors = " ".join(("п: " if is_seller else "к: ") + content[:30] for is_seller, content in near)
        context = f"{left[-40:]} [{candidate[:40]}] {right[:40]} | {neighbors}"
        contexts.append(encode(context))
        value = amounts[candidate]
        numeric = [
            min(10, math.log10(value + 1)) / 10,
            bool(value and value == largest),
            min(len(candidate), 32) / 32,
            min(sum(char.isdigit() for char in candidate), 12) / 12,
            min(len(spans), 5) / 5,
            index / max(1, len(messages) - 1),
            min(len(names), 16) / 16,
            candidate in seller,
            not left.strip() and not right.strip(" .!?"),
            "?" in text or "❓" in text,
        ]
        dense = section + numeric + cue_flags(left[-90:]) + cue_flags(right[:90]) + cue_flags(neighbors)
        if with_offer_context:
            signals = {**summary, **offer_features[candidate]}
            dense.extend(signals.get(name, 0) / 3 for name in CONTEXT_FIELDS)
        features.append(dense)
    gold = names.index(target) + 1 if target in by_candidate else 0
    return names, np.asarray(contexts, dtype=np.int16), np.asarray(features, dtype=np.float32), gold


def batches(examples, batch_size, seed=None):
    indices = [i for i, example in enumerate(examples) if example is not None]
    if seed is not None:
        rng = random.Random(seed)
        rng.shuffle(indices)
    indices.sort(key=lambda i: (len(examples[i][0]) - 1).bit_length())
    batches = [indices[i:i + batch_size] for i in range(0, len(indices), batch_size)]
    if seed is not None:
        rng.shuffle(batches)
    return batches


def pack(examples, indices, device):
    selected = [examples[i] for i in indices]
    largest = max(len(row[0]) for row in selected)
    slots = 1 << (largest - 1).bit_length()
    chars = np.zeros((len(indices), slots, TEXT_LENGTH), dtype=np.int64)
    features = np.zeros((len(indices), slots, selected[0][2].shape[1]), dtype=np.float32)
    valid = np.zeros((len(indices), slots), dtype=np.float32)
    gold = []
    for i, (names, encoded, data, target) in enumerate(selected):
        count = len(names)
        chars[i, :count] = encoded
        features[i, :count] = data
        valid[i, :count] = 1
        gold.append(target)
    return tuple(torch.from_numpy(value).to(device) for value in (
        chars, features, valid, np.asarray(gold, dtype=np.int64),
    ))


class CharacterCNN(nn.Module):
    def __init__(self, feature_count=FEATURE_COUNT):
        super().__init__()
        self.embedding = nn.Embedding(len(CHAR_IDS) + 2, 24, padding_idx=0)
        self.conv = nn.Sequential(
            nn.Conv1d(24, 40, kernel_size=5, padding=2), nn.GELU(),
            nn.Conv1d(40, 48, kernel_size=5, padding=2), nn.GELU(),
        )
        self.candidate = nn.Sequential(
            nn.Linear(96 + feature_count, 80), nn.LayerNorm(80), nn.GELU(), nn.Dropout(.15),
        )
        self.rank = nn.Sequential(nn.Linear(160, 64), nn.GELU(), nn.Dropout(.15), nn.Linear(64, 1))
        self.none = nn.Sequential(nn.Linear(160, 40), nn.GELU(), nn.Linear(40, 1))

    def forward(self, chars, features, valid):
        batch, slots, length = chars.shape
        flat = chars.reshape(batch * slots, length)
        mask = (flat != 0).unsqueeze(1).to(features.dtype)
        sequence = self.conv(self.embedding(flat).transpose(1, 2)) * mask
        pooled = torch.cat((sequence.amax(-1), sequence.sum(-1) / mask.sum(-1).clamp_min(1)), dim=-1)
        candidate = self.candidate(torch.cat((pooled.reshape(batch, slots, -1), features), dim=-1))
        active = valid.unsqueeze(-1)
        average = (candidate * active).sum(1) / active.sum(1)
        maximum = (candidate - 10_000 * (1 - active)).amax(1)
        context = average[:, None, :].expand_as(candidate)
        prices = self.rank(torch.cat((candidate, context), dim=-1)).squeeze(-1) - 10_000 * (1 - valid)
        none = self.none(torch.cat((average, maximum), dim=-1))
        return torch.cat((none, prices), dim=1)


@torch.inference_mode()
def candidate_margins(model, examples, batch_size, device):
    model.eval()
    margins = [np.empty(0)] * len(examples)
    for indices in batches(examples, batch_size):
        chars, features, valid, _ = pack(examples, indices, device)
        scores = model(chars, features, valid).float().cpu().numpy()
        for i, logits in zip(indices, scores, strict=True):
            margins[i] = logits[1:len(examples[i][0]) + 1] - logits[0]
    return margins
