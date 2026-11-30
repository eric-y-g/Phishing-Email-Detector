"""
Clean the Kaggle phishing corpora and write fixed train/val/test splits.

Outputs (all under Data/prepared/):
  all/{train,val,test}.csv     all 6 source corpora (Exp 1, Exp 3)
  sender/{train,val,test}.csv  only the 4 corpora with sender info, rows with a
                               sender domain (Exp 2)

Columns: sender_domain, subject, body, urls, label, source

The sender splits are subsets of the matching "all" splits, so no email is in
train for one dataset and in test for the other.

phishing_email.csv is not used: it is the same 6 corpora already merged and
preprocessed, with no source column.
"""

import csv
import hashlib
import html
import random
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from email.utils import parseaddr
from pathlib import Path

DATA_DIR = Path("Data")
OUTPUT_DIR = DATA_DIR / "prepared"
csv.field_size_limit(32 * 1024 * 1024)  # Some bodies exceed the default limit.

SENDER_FILES = ["CEAS_08.csv", "Nazario.csv", "Nigerian_Fraud.csv", "SpamAssasin.csv"]
NO_SENDER_FILES = ["Enron.csv", "Ling.csv"]

SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42
MIN_TEMPLATE_WORDS = 20
FIELDS = ["sender_domain", "subject", "body", "urls", "label", "source"]

URL_RE = re.compile(r"\b(?:https?://|www\.)[^\s<>]+")
NUM_RE = re.compile(r"\d+")
WORD_RE = re.compile(r"\w+")
EMAIL_RE = re.compile(r"\b[\w.+-]+@([\w-]+(?:\.[\w-]+)+)\b")
DOMAIN_RE = re.compile(r"^[\w-]+(?:\.[\w-]+)+$")
HTML_TAG_RE = re.compile(r"<\s*/?\s*[a-zA-Z][^>]*>")


@dataclass(frozen=True)
class Email:
    sender_domain: str
    subject: str
    body: str
    urls: str
    label: int
    source: str

    @property
    def text(self) -> str:
        return "\n\n".join(part for part in (self.subject, self.body) if part)

    def as_row(self) -> dict:
        return {field: getattr(self, field) for field in FIELDS}


# ---------------------------------------------------------------- cleaning

def normalize(text: str) -> str:
    """Case- and whitespace-insensitive form, used only for dedup keys."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def extract_domain(sender: str) -> str:
    """'Jane Doe <jane@Example.org>' -> 'example.org'. Empty if none found."""
    _, address = parseaddr(sender)
    if "@" in address:
        domain = address.rsplit("@", 1)[1].strip().strip(">").lower()
        if DOMAIN_RE.match(domain):
            return domain
    match = EMAIL_RE.search(sender)
    return match.group(1).lower() if match else ""


def clean_text(text: str) -> str:
    """Strip HTML, reduce email addresses to their domain, tidy whitespace."""
    if HTML_TAG_RE.search(text):
        text = HTML_TAG_RE.sub(" ", text)
    text = html.unescape(text)
    text = EMAIL_RE.sub(lambda m: m.group(1).lower(), text)
    lines = (" ".join(line.split()) for line in text.splitlines())
    return "\n".join(line for line in lines if line).strip()


# ---------------------------------------------------------------- loading

def read_corpus(filename: str) -> list[Email]:
    emails = []
    with (DATA_DIR / filename).open(newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f, strict=True):
            if None in row or None in row.values():
                continue
            label = row["label"].strip()
            if label not in ("0", "1"):
                continue
            emails.append(Email(
                sender_domain=extract_domain(row.get("sender", "")),
                subject=clean_text(row.get("subject", "")),
                body=clean_text(row.get("body", "")),
                urls=row.get("urls", "").strip(),
                label=int(label),
                source=filename.removesuffix(".csv"),
            ))
    return emails


def deduplicate(emails: list[Email]) -> dict[bytes, Email]:
    """Keep the first copy of each subject+body; drop texts seen with both labels."""
    unique: dict[bytes, Email] = {}
    conflicts: set[bytes] = set()
    for email in emails:
        text = normalize(email.text)
        if not text:
            continue
        key = hashlib.sha256(text.encode("utf-8")).digest()
        if key in conflicts:
            continue
        previous = unique.get(key)
        if previous is None:
            unique[key] = email
        elif previous.label != email.label:
            del unique[key]
            conflicts.add(key)
    print(f"dedup: {len(emails)} -> {len(unique)} ({len(conflicts)} label conflicts dropped)")
    return unique


# ---------------------------------------------------------------- splitting

def group_templates(emails: dict[bytes, Email]) -> list[list[Email]]:
    """Group near-identical bodies (same words once URLs and numbers are masked)."""
    groups = defaultdict(list)
    for key, email in emails.items():
        body = URL_RE.sub(" urlplaceholder ", normalize(email.body))
        words = WORD_RE.findall(NUM_RE.sub("0", body))
        if len(words) >= MIN_TEMPLATE_WORDS:
            template_key = hashlib.sha256(" ".join(words).encode("utf-8")).digest()
            groups[("template", template_key)].append(email)
        else:
            groups[("email", key)].append(email)
    return list(groups.values())


def split_groups(groups: list[list[Email]], seed: int) -> dict[str, list[Email]]:
    """
    Assign whole template groups to one split, so near-duplicates never cross
    train/val/test. Stratified by each group's majority (source, label).
    """
    rng = random.Random(seed)
    strata = defaultdict(list)
    for group in groups:
        stratum = Counter((e.source, e.label) for e in group).most_common(1)[0][0]
        strata[stratum].append(group)

    splits = {name: [] for name in SPLIT_RATIOS}
    train_cut = SPLIT_RATIOS["train"]
    val_cut = train_cut + SPLIT_RATIOS["val"]
    for stratum in sorted(strata):
        stratum_groups = strata[stratum]
        rng.shuffle(stratum_groups)
        total = sum(len(g) for g in stratum_groups)
        seen = 0
        for group in stratum_groups:
            position = seen / total
            name = "train" if position < train_cut else "val" if position < val_cut else "test"
            splits[name].extend(group)
            seen += len(group)

    for emails in splits.values():
        rng.shuffle(emails)
    return splits


# ---------------------------------------------------------------- output

def write_splits(splits: dict[str, list[Email]], name: str) -> None:
    out_dir = OUTPUT_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, emails in splits.items():
        with (out_dir / f"{split}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(email.as_row() for email in emails)

    print(f"\n[{name}]")
    for split, emails in splits.items():
        labels = Counter(e.label for e in emails)
        sources = Counter(e.source for e in emails)
        print(f"  {split:5} {len(emails):6}  label0={labels[0]} label1={labels[1]}  {dict(sorted(sources.items()))}")


def main():
    emails = []
    for filename in SENDER_FILES + NO_SENDER_FILES:
        corpus = read_corpus(filename)
        print(f"loaded {filename}: {len(corpus)}")
        emails.extend(corpus)

    unique = deduplicate(emails)
    all_splits = split_groups(group_templates(unique), seed=SEED)
    write_splits(all_splits, "all")

    sender_sources = {f.removesuffix(".csv") for f in SENDER_FILES}
    sender_splits = {
        split: [e for e in rows if e.source in sender_sources and e.sender_domain]
        for split, rows in all_splits.items()
    }
    dropped = sum(
        1 for rows in all_splits.values() for e in rows
        if e.source in sender_sources and not e.sender_domain
    )
    print(f"\nsender dataset: dropped {dropped} emails from sender corpora with no parseable sender")
    write_splits(sender_splits, "sender")


if __name__ == "__main__":
    main()
