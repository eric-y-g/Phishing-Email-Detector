# Phishing Email Detector

CSC413 project: fine-tuned DistilBERT vs. a TF-IDF baseline for phishing email detection.

to prepare data run:
```bash
python3 src/download_data.py   # downloads the Kaggle dataset into Data/
python3 src/prepare_data.py    # cleans it and writes the train/val/test splits
```

The source is the [Kaggle phishing email dataset](https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset).
`prepare_data.py` writes train/val/test CSVs to:

- `Data/prepared/all/`: all 6 corpora, original text
- `Data/prepared/all_nostop/`: the same emails and splits, with stop words removed
- `Data/prepared/sender/`: the 4 corpora with sender info (domain only)
