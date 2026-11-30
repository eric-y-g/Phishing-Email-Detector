# Phishing Email Detector

CSC413 project: fine-tuned DistilBERT vs. a TF-IDF baseline for phishing email detection.

## Data

Download the [Kaggle phishing email dataset](https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset)
into `Data/` (gitignored):

```bash
curl -L -o ds.zip https://www.kaggle.com/api/v1/datasets/download/naserabdullahalam/phishing-email-dataset
unzip ds.zip -d Data && rm ds.zip
```

## Prepare the splits

From the repo root (standard library only):

```bash
python3 src/prepare_data.py
```

This writes train/val/test CSVs to `Data/prepared/all/` (all 6 corpora) and
`Data/prepared/sender/` (the 4 corpora with sender info, domain only).
