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

to train, import `src/train.py` from a notebook in `src/`, e.g. `src/sender_ablation.ipynb`.
Results go to `Data/results/`.

<!--the stuff above doesn't matter -->

<!-- Introduction -->

<!-- Model: 
    - figure/diagram of model architecture (show steps involved in computing forward pass)
    - count the # of parameters in the model, and a description of where the parameters come from
    - examples of how model performs on 2 REAL examples from the test set
        - 1 successful example
        - 1 unsuccessful example
-->

<!-- Data:
    - describe source of data
    - provide summary statistics of the data to help interpret results (similar to proposal)
    - describe how the data was transformed (augmentation, cleaning, etc.)
    - if appropriate to the project, describe how train/val/test sets were split
-->

<!-- Training:
    - show training curve for final model
    - description of how hyperparameters were tuned
-->

<!-- Results:
    - describe the quantitative measure used to evaluate the result
    - describe the quantitative AND qualitative results
    - justification that the implemented method performed reasonable, given the difficulty of the problem
        - OR a hypothesis on why it doesn't
-->

<!-- Ethical Cosndieration:
    - description of a use of this system that could raise ethical issues
        - are there limitations to the model, or training data? 
-->

<!-- Authors:
    - description of how work was split
-->