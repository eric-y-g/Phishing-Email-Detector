"""
Fine-tune DistilBERT on the prepared splits and evaluate it on the test set.

Shared by every experiment: pick the dataset, the input fields, and which
source corpora to train on. Training loop and metrics come from Jackson's
single-source notebook.

Usage from a notebook in src/:
    from train import TrainConfig, train_and_evaluate, save_results
    config = TrainConfig(dataset="sender", fields=("sender", "subject", "body"), train="all")
    results = train_and_evaluate(config)
    save_results(results, config.default_output())

train choices:
    all            one model on every training source together
    each           one model per source (single-source generalization)
    leave-one-out  one model per source, trained on all the *other* sources
    <source name>  one model on that source only, e.g. CEAS_08

Input layout (fields in the order given, sender always placed first):
    [CLS] sender (fixed width, padded) [SEP] subject [SEP] body [SEP]
The sender is cut or padded to sender_tokens (30) so the subject/body always
start at the same position. Padding inside the sequence is masked out.
Subject and body share the remaining budget; the longer one is trimmed first.
"""

from __future__ import annotations

import csv
import json
import random
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREPARED_DIR = PROJECT_ROOT / "Data" / "prepared"
RESULTS_DIR = PROJECT_ROOT / "Data" / "results"

DATASETS = ("all", "all_nostop", "sender")
FIELDS = ("sender", "subject", "body")
TRAIN_MODES = ("all", "each", "leave-one-out")
DEFAULT_MODEL = "distilbert-base-uncased"

csv.field_size_limit(32 * 1024 * 1024)  # some bodies exceed the default limit


@dataclass
class TrainConfig:
    dataset: str = "all"                         # folder under Data/prepared/
    fields: tuple[str, ...] = ("subject", "body")
    train: str = "all"                           # all | each | leave-one-out | <source>
    model_name: str = DEFAULT_MODEL
    epochs: int = 3
    batch_size: int = 8
    learning_rate: float = 2e-5
    max_length: int = 128                        # total tokens, up to 512
    sender_tokens: int = 30                      # fixed width of the sender segment
    seed: int = 42
    save_predictions: bool = False               # write per-email test predictions to CSV
    limit: Optional[int] = None                  # cap rows per split, for quick smoke tests

    def __post_init__(self) -> None:
        self.fields = tuple(self.fields)
        if self.dataset not in DATASETS:
            raise ValueError(f"dataset must be one of {DATASETS}, got {self.dataset!r}")
        if not self.fields or any(f not in FIELDS for f in self.fields):
            raise ValueError(f"fields must be a non-empty subset of {FIELDS}, got {self.fields}")
        if len(set(self.fields)) != len(self.fields):
            raise ValueError(f"duplicate field in {self.fields}")
        # sender goes first so it sits at a fixed position
        self.fields = tuple(sorted(self.fields, key=FIELDS.index))

    def default_output(self) -> Path:
        name = f"{self.dataset}__{'+'.join(self.fields)}__{self.train}__len{self.max_length}"
        return RESULTS_DIR / f"{name}.json"


# ---------------------------------------------------------------- data

def read_split(dataset: str, split: str, limit: Optional[int] = None) -> list[dict[str, Any]]:
    path = PREPARED_DIR / dataset / f"{split}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: run src/download_data.py then src/prepare_data.py")
    rows = []
    with path.open(encoding="utf-8", newline="") as file:
        for index, row in enumerate(csv.DictReader(file)):
            rows.append({
                "index": index,  # row number in the CSV, to look emails up later
                "sender": row.get("sender_domain", ""),
                "subject": row.get("subject", ""),
                "body": row.get("body", ""),
                "label": int(row["label"]),
                "source": row["source"],
            })
            if limit is not None and len(rows) >= limit:
                break
    return rows


def plan_runs(mode: str, sources: list[str]) -> list[tuple[str, list[str]]]:
    """Return (run name, training sources) for each model to train."""
    if mode == "all":
        return [("all", sources)]
    if mode == "each":
        return [(source, [source]) for source in sources]
    if mode == "leave-one-out":
        return [(f"without_{held}", [s for s in sources if s != held]) for held in sources]
    if mode in sources:
        return [(mode, [mode])]
    raise ValueError(f"train must be one of {TRAIN_MODES} or a source in {sources}, got {mode!r}")


def longest_first(lengths: list[int], budget: int) -> list[int]:
    """Trim the longest segments first until the total fits the budget."""
    if sum(lengths) <= budget:
        return lengths
    low, high = 0, max(lengths)
    while low < high:  # largest cap with sum(min(length, cap)) <= budget
        mid = (low + high + 1) // 2
        if sum(min(length, mid) for length in lengths) <= budget:
            low = mid
        else:
            high = mid - 1
    kept = [min(length, low) for length in lengths]
    spare = budget - sum(kept)
    # leftover tokens go to the originally longer segment (later one on ties), like Hugging Face
    for i in sorted(range(len(kept)), key=lambda j: (lengths[j], j), reverse=True):
        if spare and lengths[i] > kept[i]:
            kept[i] += 1
            spare -= 1
    return kept


def encode_batch(tokenizer, rows, fields, max_length, sender_tokens) -> dict[str, torch.Tensor]:
    cls, sep, pad = tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id
    pieces = {
        field: tokenizer(
            [row[field] for row in rows],
            add_special_tokens=False,
            truncation=True,
            max_length=max_length,
        )["input_ids"]
        for field in fields
    }
    fixed = sender_tokens if "sender" in fields else 0
    budget = max_length - 1 - len(fields) - fixed  # [CLS] + one [SEP] per field
    if budget < 0:
        raise ValueError(f"max_length {max_length} too small for fields {fields}")
    variable = [field for field in fields if field != "sender"]

    all_ids, all_masks = [], []
    for i in range(len(rows)):
        keep = dict(zip(variable, longest_first([len(pieces[f][i]) for f in variable], budget)))
        ids, mask = [cls], [1]
        for field in fields:
            tokens = pieces[field][i]
            if field == "sender":
                tokens = tokens[:sender_tokens]
                filler = sender_tokens - len(tokens)
                ids += tokens + [pad] * filler + [sep]
                mask += [1] * len(tokens) + [0] * filler + [1]
            else:
                tokens = tokens[:keep[field]]
                ids += tokens + [sep]
                mask += [1] * (len(tokens) + 1)
        all_ids.append(ids)
        all_masks.append(mask)

    width = max(len(ids) for ids in all_ids)
    return {
        "input_ids": torch.tensor([ids + [pad] * (width - len(ids)) for ids in all_ids]),
        "attention_mask": torch.tensor([m + [0] * (width - len(m)) for m in all_masks]),
        "labels": torch.tensor([row["label"] for row in rows], dtype=torch.long),
    }


# ---------------------------------------------------------------- metrics

def classification_metrics(labels: list[int], predictions: list[int]) -> dict[str, Any]:
    tp = sum(y == 1 and p == 1 for y, p in zip(labels, predictions))
    tn = sum(y == 0 and p == 0 for y, p in zip(labels, predictions))
    fp = sum(y == 0 and p == 1 for y, p in zip(labels, predictions))
    fn = sum(y == 1 and p == 0 for y, p in zip(labels, predictions))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    total = len(labels)
    return {
        "count": total,
        "accuracy": (tp + tn) / total if total else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": {
            "true_positive": tp,
            "false_positive": fp,
            "true_negative": tn,
            "false_negative": fn,
        },
    }


def summarize(rows, predictions, losses) -> dict[str, Any]:
    metrics = classification_metrics([row["label"] for row in rows], predictions)
    metrics["loss"] = sum(losses) / len(losses) if losses else 0.0
    return metrics


# ---------------------------------------------------------------- training

def _progress_every(total_batches: int) -> int:
    return max(1, total_batches // 25)


def evaluate(model, loader, device, description) -> tuple[list[int], list[float], list[float]]:
    """Return predictions, per-email loss, and P(phishing) for every email in loader order."""
    predictions, losses, probabilities = [], [], []
    every = _progress_every(len(loader))
    started = time.perf_counter()
    model.eval()
    with torch.no_grad():
        for batch_index, batch in enumerate(loader, start=1):
            batch = {key: value.to(device) for key, value in batch.items()}
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            predictions += logits.argmax(dim=-1).cpu().tolist()
            probabilities += logits.softmax(dim=-1)[:, 1].cpu().tolist()
            losses += torch.nn.functional.cross_entropy(logits, batch["labels"], reduction="none").cpu().tolist()
            if batch_index % every == 0 or batch_index == len(loader):
                print(f"{description}: batch {batch_index:,}/{len(loader):,} "
                      f"({time.perf_counter() - started:.0f}s)", flush=True)
    return predictions, losses, probabilities


def train_one(config, train_rows, val_rows, collate, device, seed, name):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name,
        num_labels=2,
        trust_remote_code=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    train_loader = DataLoader(train_rows, batch_size=config.batch_size, shuffle=True,
                              collate_fn=collate, generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_rows, batch_size=config.batch_size, shuffle=False, collate_fn=collate)

    best_f1, best_epoch, best_state, history = -1.0, 0, None, []
    for epoch in range(1, config.epochs + 1):
        model.train()
        loss_total, correct = 0.0, 0
        every = _progress_every(len(train_loader))
        started = time.perf_counter()
        for batch_index, batch in enumerate(train_loader, start=1):
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad()
            outputs = model(**batch)
            loss = outputs.loss
            loss_total += loss.item() * batch["labels"].size(0)
            correct += (outputs.logits.argmax(dim=-1) == batch["labels"]).sum().item()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            if batch_index % every == 0 or batch_index == len(train_loader):
                print(f"[{name}] epoch {epoch}/{config.epochs} batch {batch_index:,}/{len(train_loader):,} "
                      f"loss={loss.item():.4f} ({time.perf_counter() - started:.0f}s)", flush=True)

        val_predictions, val_losses, _ = evaluate(model, val_loader, device, f"[{name}] epoch {epoch} validation")
        val_metrics = summarize(val_rows, val_predictions, val_losses)
        history.append({
            "epoch": epoch,
            "train_loss": loss_total / len(train_rows),
            "train_accuracy": correct / len(train_rows),
            "validation_loss": val_metrics["loss"],
            "validation_accuracy": val_metrics["accuracy"],
            "validation_f1": val_metrics["f1"],
        })
        print(f"[{name}] epoch {epoch}: validation F1={val_metrics['f1']:.4f} "
              f"accuracy={val_metrics['accuracy']:.4f}", flush=True)
        if val_metrics["f1"] > best_f1:
            best_f1, best_epoch = val_metrics["f1"], epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model, best_epoch, history


def train_and_evaluate(config: TrainConfig, output_path: Optional[Path] = None) -> dict[str, Any]:
    """Train every model the config asks for, evaluate on the test split, return the results."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_rows = read_split(config.dataset, "train", config.limit)
    val_rows = read_split(config.dataset, "val", config.limit)
    test_rows = read_split(config.dataset, "test", config.limit)
    sources = sorted({row["source"] for row in train_rows})
    runs = plan_runs(config.train, sources)
    print(f"Dataset {config.dataset}: {len(train_rows):,} train, {len(val_rows):,} val, "
          f"{len(test_rows):,} test. Fields: {', '.join(config.fields)}. "
          f"{len(runs)} model(s) to train. Device: {device}.", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(config.model_name, trust_remote_code=True)

    def collate(rows):
        return encode_batch(tokenizer, rows, config.fields, config.max_length, config.sender_tokens)

    test_loader = DataLoader(test_rows, batch_size=config.batch_size, shuffle=False, collate_fn=collate)
    output_path = Path(output_path) if output_path else config.default_output()

    results = []
    for run_index, (name, training_sources) in enumerate(runs):
        chosen = set(training_sources)
        run_train = [row for row in train_rows if row["source"] in chosen]
        run_val = [row for row in val_rows if row["source"] in chosen]
        print(f"\n[{name}] training on {', '.join(training_sources)}: "
              f"{len(run_train):,} train / {len(run_val):,} val emails", flush=True)

        model, best_epoch, history = train_one(config, run_train, run_val, collate, device,
                                               config.seed + run_index, name)
        predictions, losses, probabilities = evaluate(model, test_loader, device, f"[{name}] test")

        by_source = defaultdict(lambda: ([], [], []))
        for row, prediction, loss in zip(test_rows, predictions, losses):
            group = by_source[row["source"]]
            group[0].append(row)
            group[1].append(prediction)
            group[2].append(loss)
        other = [(r, p, l) for r, p, l in zip(test_rows, predictions, losses) if r["source"] not in chosen]

        results.append({
            "training_source": name,
            "training_sources": training_sources,
            "train_count": len(run_train),
            "validation_count": len(run_val),
            "best_epoch": best_epoch,
            "history": history,
            "test_mixed": summarize(test_rows, predictions, losses),
            # test emails from sources the model never trained on (None when it saw them all)
            "test_other_sources": summarize(*map(list, zip(*other))) if other else None,
            "test_by_source": {s: summarize(*group) for s, group in sorted(by_source.items())},
        })
        print(f"[{name}] test F1={results[-1]['test_mixed']['f1']:.4f} "
              f"accuracy={results[-1]['test_mixed']['accuracy']:.4f} (best epoch {best_epoch})", flush=True)

        if config.save_predictions:
            write_predictions(output_path.with_suffix("") / f"predictions_{name}.csv",
                              test_rows, predictions, probabilities)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    config_dict = asdict(config)
    config_dict["fields"] = list(config.fields)
    return {
        "config": config_dict,
        # top-level keys kept from the single-source notebook so old plotting code still works
        "model": config.model_name,
        "input_fields": list(config.fields),
        "max_length": config.max_length,
        "epochs": config.epochs,
        "batch_size": config.batch_size,
        "learning_rate": config.learning_rate,
        "selection_metric": "validation F1",
        "test_metric_positive_label": 1,
        "device": str(device),
        "results": results,
    }


# ---------------------------------------------------------------- saving

def write_predictions(path: Path, rows, predictions, probabilities) -> None:
    """One line per test email; 'index' is its row number in Data/prepared/<dataset>/test.csv."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["index", "source", "label", "prediction", "phishing_probability"])
        for row, prediction, probability in zip(rows, predictions, probabilities):
            writer.writerow([row["index"], row["source"], row["label"], prediction, f"{probability:.6f}"])
    print(f"Predictions written to {path}", flush=True)


def save_results(results: dict[str, Any], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
        file.write("\n")
    print(f"Results written to {path}", flush=True)


def load_results(path: Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)

