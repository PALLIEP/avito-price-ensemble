"""Train the four price models, calibrate the ensemble and write answer.csv."""

import argparse
import csv
import hashlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import catboost
import numpy as np
import scipy
import torch
from catboost import CatBoostRanker

from catboost_price import RankingData, fit_feature_columns
from char_cnn_price import FEATURE_COUNT, CharacterCNN, batches, candidate_margins, make_example, pack
from offer_context import CONTEXT_FIELDS, enhanced_ranking_group, enhanced_sparse_features
from price_model import (
    NONE, VERTICALS, SparseRows, candidate_occurrences, dialogue_key, fit_sparse_logistic,
    load, metric, predictions_for, prepare_training, thresholds_for,
)


SEED = 42
FOLDS = 3
THREADS = 8
BATCH_SIZE = 32
CNN_EPOCHS = {False: 9, True: 10}
CAT_TREES = 450
LOGISTIC_EPOCHS = 230
SERVICES = "Services"
REGULAR = "Goods_Transport_Realty"


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def fold_assignments(rows):
    strata = defaultdict(list)
    for i, row in enumerate(rows):
        strata[row[1], row[3] != NONE].append(i)
    generator = random.Random(SEED)
    folds = np.empty(len(rows), dtype=np.int16)
    for stratum, indices in sorted(strata.items()):
        generator.shuffle(indices)
        for offset, index in enumerate(indices):
            folds[index] = offset % FOLDS
    return folds


def fit_cnn(rows, with_context, device):
    torch.manual_seed(SEED)
    examples = [
        example for row in rows
        if (example := make_example(row, training=True, with_offer_context=with_context)) is not None
    ]
    features = FEATURE_COUNT + (len(CONTEXT_FIELDS) if with_context else 0)
    model = CharacterCNN(features).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    label = "CNN with offer context" if with_context else "original CNN"
    for epoch in range(1, CNN_EPOCHS[with_context] + 1):
        started = time.monotonic()
        model.train()
        for indices in batches(examples, BATCH_SIZE, seed=SEED + epoch):
            chars, numeric, valid, gold = pack(examples, indices, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(chars, numeric, valid)
            loss = (torch.logsumexp(logits, dim=1) - logits.gather(1, gold[:, None]).squeeze(1)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        loss_value = loss.item()
        if not np.isfinite(loss_value):
            raise FloatingPointError(f"{label} had a nonfinite loss in epoch {epoch}.")
        print(f"{label} epoch {epoch}/{CNN_EPOCHS[with_context]} ({time.monotonic() - started:.1f}s)", flush=True)
    return model


def fit_components(rows, device):
    groups = [enhanced_ranking_group(row) for row in rows]
    labeled_groups = [group for group in groups if any(option[3] for option in group)]
    columns = fit_feature_columns(labeled_groups, extra_fields=CONTEXT_FIELDS)
    ranking = RankingData(groups, columns, training=True)
    del groups, labeled_groups
    cat = CatBoostRanker(
        loss_function="PairLogit", iterations=CAT_TREES, depth=6, learning_rate=.08,
        random_seed=SEED, thread_count=THREADS, allow_writing_files=False, verbose=150,
    )
    cat.fit(ranking.pool)
    del ranking
    logistic = fit_sparse_logistic(SparseRows(rows, enhanced_sparse_features), LOGISTIC_EPOCHS)
    original_cnn = fit_cnn(rows, False, device)
    context_cnn = fit_cnn(rows, True, device)
    return {"columns": columns, "catboost": cat, "logistic": logistic,
            "original_cnn": original_cnn, "context_cnn": context_cnn}


def score_routed(rows, components, device):
    """Return one pair of scores per candidate in each original row."""
    outputs = [None] * len(rows)
    for service in (False, True):
        indices = [i for i, row in enumerate(rows) if (row[1] == SERVICES) == service]
        if not indices:
            continue
        part = [rows[i] for i in indices]
        cnn = components["context_cnn" if service else "original_cnn"]
        examples = [make_example(row, with_offer_context=service) for row in part]
        names = [example[0] if example is not None else [] for example in examples]
        cnn_scores = candidate_margins(cnn, examples, BATCH_SIZE, device)
        if not any(names):
            for index in indices:
                outputs[index] = [], np.empty((0, 2))
            continue
        if service:
            sparse = SparseRows(part, enhanced_sparse_features)
            other_names = [sparse.candidates[a:b] for a, b in zip(sparse.splits, sparse.splits[1:])]
            values = sparse.scores(components["logistic"])
            other_scores = [values[a:b] for a, b in zip(sparse.splits, sparse.splits[1:])]
        else:
            groups = [enhanced_ranking_group(row) for row in part]
            other_names = [[entry[0] for entry in group[1:]] for group in groups]
            ranking = RankingData(groups, components["columns"])
            values = components["catboost"].predict(ranking.pool, thread_count=THREADS)
            other_scores = [
                values[a + 1:b] - values[a] if a < b else values[:0]
                for a, b in zip(ranking.splits, ranking.splits[1:])
            ]
        if names != other_names:
            raise ValueError("The two models did not score identical candidate lists.")
        for i, name, first, second in zip(indices, names, cnn_scores, other_scores, strict=True):
            outputs[i] = name, np.column_stack((first, second))
    return outputs


def two_score_fit(rows, scored, indices):
    matrix, target, weights = [], [], []
    for i in indices:
        names, values = scored[i]
        matrix.extend(values)
        target.extend(name == rows[i][3] for name in names)
        if names:
            weights.extend([len(names) ** -.5] * len(names))
    matrix, target, weights = np.asarray(matrix), np.asarray(target), np.asarray(weights)
    weights /= weights.sum()
    mean = np.average(matrix, axis=0, weights=weights)
    scale = np.maximum(1e-8, np.sqrt(np.average((matrix - mean) ** 2, axis=0, weights=weights)))
    design = np.column_stack((np.ones(len(matrix)), (matrix - mean) / scale))
    coefficients = np.zeros(3)
    ridge = np.diag((0.0, .003, .003))
    for _ in range(25):
        probability = 1 / (1 + np.exp(-np.clip(design @ coefficients, -40, 40)))
        gradient = design.T @ (weights * (probability - target)) + ridge @ coefficients
        curvature = weights * probability * (1 - probability)
        step = np.linalg.solve(design.T @ (curvature[:, None] * design) + ridge, gradient)
        coefficients -= step
        if np.max(np.abs(step)) < 1e-7:
            break
    slopes = coefficients[1:] / scale
    return {"intercept": float(coefficients[0] - mean @ slopes), "weights": slopes.tolist()}


def segment(row):
    return SERVICES if row[1] == SERVICES else REGULAR


def top_candidate(scored, parameters):
    names, values = scored
    if not names:
        return NONE, -np.inf
    scores = parameters["intercept"] + values @ np.asarray(parameters["weights"])
    best = int(scores.argmax())
    return names[best], float(scores[best])


def calibrate(rows, scored, folds):
    choices = [(NONE, -np.inf)] * len(rows)
    models, thresholds = {}, {}
    for branch in (REGULAR, SERVICES):
        indices = np.asarray([i for i, row in enumerate(rows) if segment(row) == branch])
        for fold in range(FOLDS):
            fitting = indices[folds[indices] != fold]
            held_out = indices[folds[indices] == fold]
            blend = two_score_fit(rows, scored, fitting)
            for index in held_out:
                choices[index] = top_candidate(scored[index], blend)
        route_thresholds = thresholds_for([rows[i] for i in indices], [choices[i] for i in indices])
        thresholds.update({vertical: route_thresholds[vertical] for vertical in VERTICALS
                           if (vertical == SERVICES) == (branch == SERVICES)})
        models[branch] = two_score_fit(rows, scored, indices)
    result = metric(rows, predictions_for(rows, choices, thresholds))
    return {"models": models, "thresholds": thresholds}, result


def versions():
    return {"torch": torch.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
            "catboost": catboost.__version__}


def training_manifest(rows, device):
    digest = hashlib.sha256()
    for row in rows:
        digest.update(dialogue_key(row))
        digest.update(row[3].encode() + b"\0")
    # Cached fold scores apply only to these exact model implementations.
    code = hashlib.sha256()
    for path in sorted(Path(__file__).resolve().parent.glob("*.py")):
        code.update(path.name.encode() + b"\0" + path.read_bytes())
    return {"seed": SEED, "folds": FOLDS, "torch_device": device.type,
            "device_name": torch.xpu.get_device_name(device) if device.type == "xpu" else "CPU",
            "epochs_original_cnn": CNN_EPOCHS[False], "epochs_context_cnn": CNN_EPOCHS[True],
            "catboost_trees": CAT_TREES, "logistic_epochs": LOGISTIC_EPOCHS,
            "batch_size": BATCH_SIZE, "threads": THREADS, "versions": versions(),
            "data_sha256": digest.hexdigest(), "code_sha256": code.hexdigest()}


def load_fold_scores(path, rows):
    with np.load(path, allow_pickle=False) as stored:
        names = [sorted(candidate_occurrences(row[2])) for row in rows]
        counts = stored["counts"]
        if counts.tolist() != [len(group) for group in names]:
            raise ValueError(f"{path} has incompatible candidate counts.")
        values = stored["values"]
        offsets = np.cumsum([0, *counts])
        if values.shape != (offsets[-1], 2):
            raise ValueError(f"{path} has incomplete candidate scores.")
        return [(group, values[a:b]) for group, a, b in zip(names, offsets[:-1], offsets[1:], strict=True)]


def write_components(path, components):
    path.mkdir(parents=True, exist_ok=True)
    components["catboost"].save_model(path / "catboost.cbm")
    write_json(path / "catboost_features.json", components["columns"])
    np.savez_compressed(path / "logistic.npz", weights=components["logistic"])
    for name in ("original_cnn", "context_cnn"):
        weights = {key: tensor.detach().cpu() for key, tensor in components[name].state_dict().items()}
        torch.save(weights, path / f"{name}.pt")


def train(data, model_dir, state_dir, device):
    rows, counts = prepare_training(load(data, "train"), load(data, "val"))
    manifest = training_manifest(rows, device)
    state_dir.mkdir(parents=True, exist_ok=True)
    marker = state_dir / "manifest.json"
    if marker.is_file() and json.loads(marker.read_text(encoding="utf-8")) != manifest:
        raise ValueError(f"Cached training state differs. Use a new --state-dir instead of {state_dir}.")
    write_json(marker, manifest)
    folds = fold_assignments(rows)
    scored = [None] * len(rows)
    print(json.dumps(counts), flush=True)
    for fold in range(FOLDS):
        indices = np.flatnonzero(folds == fold)
        evaluation = [rows[i] for i in indices]
        saved = state_dir / f"fold_{fold + 1}.npz"
        if saved.is_file():
            outputs = load_fold_scores(saved, evaluation)
            print(f"Fold {fold + 1}/{FOLDS}: loaded saved scores", flush=True)
        else:
            fitting = [row for i, row in enumerate(rows) if folds[i] != fold]
            print(f"Fold {fold + 1}/{FOLDS}: train {len(fitting)}; score {len(evaluation)} unseen chats", flush=True)
            components = fit_components(fitting, device)
            outputs = score_routed(evaluation, components, device)
            del components
            temporary = saved.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, counts=[len(names) for names, _ in outputs],
                                values=np.concatenate([matrix for _, matrix in outputs]))
            temporary.replace(saved)
        for i, result in zip(indices, outputs, strict=True):
            scored[i] = result
    parameters, diagnostic = calibrate(rows, scored, folds)
    print(f"Cross-fold diagnostic macro-F1: {diagnostic['macro_f1']:.6f}", flush=True)
    write_json(state_dir / "calibration.json", {"parameters": parameters, "diagnostic": diagnostic})
    print(f"Final refit: {len(rows)} labeled train + val dialogues", flush=True)
    components = fit_components(rows, device)
    write_components(model_dir, components)
    write_json(model_dir / "ensemble.json", parameters)
    write_json(model_dir / "training_report.json", {
        "configuration": manifest, "labeled_data": counts, "cross_fold_diagnostic": diagnostic,
    })
    return components, parameters


def read_components(model_dir, device):
    cat = CatBoostRanker()
    cat.load_model(model_dir / "catboost.cbm")
    columns = json.loads((model_dir / "catboost_features.json").read_text(encoding="utf-8"))
    with np.load(model_dir / "logistic.npz", allow_pickle=False) as data:
        logistic = data["weights"]
    loaded = {"columns": columns, "catboost": cat, "logistic": logistic}
    for name, count in (("original_cnn", FEATURE_COUNT), ("context_cnn", FEATURE_COUNT + len(CONTEXT_FIELDS))):
        model = CharacterCNN(count).to(device)
        model.load_state_dict(torch.load(model_dir / f"{name}.pt", map_location="cpu", weights_only=True))
        loaded[name] = model
    parameters = json.loads((model_dir / "ensemble.json").read_text(encoding="utf-8"))
    return loaded, parameters


def verify_submission(path, rows):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != ["chat_id", "target_price"]:
            raise ValueError("Incorrect submission header.")
        for (chat_id, _, messages, _), cells in zip(rows, reader, strict=True):
            if len(cells) != 2 or cells[0] != chat_id or not cells[1]:
                raise ValueError(f"Invalid submission row for {chat_id!r}.")
            if cells[1] != NONE and not any(
                not entry["side"] and cells[1] in entry["text"] for entry in messages
            ):
                raise ValueError(f"Prediction is not copied from the buyer for {chat_id!r}.")


def predict(data, path, components, parameters, device):
    rows = load(data, "test")
    ids = [row[0] for row in rows]
    if len(set(ids)) != len(ids) or not all(ids):
        raise ValueError("Test chat IDs must be unique and nonempty.")
    if any(row[1] not in VERTICALS for row in rows):
        raise ValueError("Test contains an unknown vertical.")
    scores = score_routed(rows, components, device)
    choices = [top_candidate(candidates, parameters["models"][segment(row)])
               for row, candidates in zip(rows, scores, strict=True)]
    predictions = predictions_for(rows, choices, parameters["thresholds"])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("chat_id", "target_price"))
        writer.writerows(zip(ids, predictions, strict=True))
    verify_submission(temporary, rows)
    temporary.replace(path)
    print(f"Verified {len(rows)} unique test rows in {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "predict", "run"))
    parser.add_argument("--data", type=Path, required=True, help="ZIP archive or directory with the source CSVs")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--state-dir", type=Path, default=Path(".training_state"))
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--device", choices=("cpu", "xpu"), default="cpu")
    args = parser.parse_args()
    if args.device == "xpu" and not torch.xpu.is_available():
        parser.error("XPU is not available in this PyTorch environment.")
    device = torch.device("xpu:0" if args.device == "xpu" else "cpu")
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.command in ("train", "run"):
        result = train(args.data, args.models, args.state_dir, device)
    else:
        result = read_components(args.models, device)
    if args.command in ("predict", "run"):
        predict(args.data, args.output, *result, device)


if __name__ == "__main__":
    main()
