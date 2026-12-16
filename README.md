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

## Introduction

This project aims to understand how different combinations of email content contributes to the effectiveness of classifying phishing emails. Using fine-tuned DistilBERT, we train and compare models that only include the message body and subject against models that additionally include the domain to determine if the classification of phishing emails improves. We also compare fine-tuned DistilBERT versus a TF-IDF baseline for phishing email detection.

## Model

Our model architecture is shown in the following diagram, where we can see the overall pipeline.
![Model Architecture Diagram](readme_assets/model_architecture_diagram_v3.png)

Our model is DistilBERT, a Transformer encoder with six layers, hidden size of 768, and twelve attention heads. It was selected since it specializes in learning contextual relationships between tokens in a sequence. The subject, body, and sender domain are tokenized with DistilBERT’s pretrained tokenizer, and the sender domain is padded to a fixed length of 30 tokens when used. These tokenized parts are all concatenated into one input sequence so the model can learn the relationships between them. This input sequence is first passed through six encoder layers to obtain a contextual representation of every token. Then the representation of the first token ([CLS]) is passed to a classification head that outputs the probability that the email is phishing or spam. The weights are all fine tuned to make the learned representations more suited for the detection task.
    <!-- - figure/diagram of model architecture (show steps involved in computing forward pass) -->

The model has about 67.0 million trainable parameters: roughly 23.8 million in the token and position embeddings, 42.5 million in the six Transformer layers (attention and feed-forward weights), and 0.6 million in the classification head.

The following two examples show how our model performs on 2 REAL examples from the test set. The predictions come from our final subject + body 2e-5 model.

**Successful example: phishing, classified as phishing (probability > 0.999).** Source: Nazario.

> **Subject:** Please update your Account Information
>
> iTunesINC Dear Customer Please note that the Apple process of updating customers' data has not been checked lately therefore accounts will be suspended for clients who did not provide us with full information of the account

**Unsuccessful example: legitimate, classified as phishing (probability > 0.999).** Source: CEAS (excerpt).

> **Subject:** Your Upcoming Scheduled Payment Alert From Chase
>
> For your Chase account ending in [redacted], the following payments will be made on 02/14/2008: [...] Cablevision 240.78
>
> This Alert was sent according to your settings. To update your settings, log on at www.Chase.com. [...]
>
> Please don't reply to this Alert. To send a secure message from your Inbox, log on at www.Chase.com

## Data

We used the Phishing Email Dataset on Kaggle [Alam, 2024](https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset). This dataset combines six public corpora (Enron,
Ling, CEAS, Nazario, Nigerian Fraud, and SpamAssassin) into a single labelled set.  

Due to privacy concerns, we omit email addresses and only use the domain of the sender address. This extends to any email addresses that appear in the message body, such as reply chains or unsubscribe instructions. Additionally, HTML tags were also stripped from the email bodies since those do not contribute to the actual contents of the message.

Stop words such as "the" and "that" are kept since DistilBERT still uses them as context due to the way it is pretrained on natural language.

Creating input sequences for emails with sender addresses require a bit more work. Since we are using the sender domain as part of the input, we first tokenize the sender domain with DistilBERT’s pretrained tokenizer, then pad it to 30 tokens. This sets the first 30 tokens of the input to the sender domains, and allows the model to learn separate features for them. A separator token is then used, followed by the remaining tokenized subject and body. Note that emails with no sender address or unparseable domains are excluded from the sender experiment, which leaves us a total of 45,362 emails (CEAS 35,101, Nazario 1,520, Nigerian Fraud 2,943, and SpamAssassin 5,798).

After duplicates are removed, the data is split into training, validation, and test sets with a 70/15/15 ratio (55,254, 11,836, and 11,834 emails). To ensure the distribution of corpora and phishing emails within each corpus is approximately even, the split was also stratified by the corpus and label. Emails generated from the same template are kept in the same set to ensure very similar messages wont appear in both training and test data. We use the same procedure on the sender subset, giving 31,730, 6,784, and 6,848 emails.

## Training

<!-- show training curve for final model -->
Below is the training curve for our final model, where we show the Cross-entropy loss and Accuracy of the Training and Validation sets.
![Model Training Curve](readme_assets/training_curve.png)

We fine-tuned distilbert-base-uncased with a batch size of 8, and a maximum sequence length of 512 tokens. We then minimized the cross-entropy loss with AdamW ($\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$), using a constant learning rate of $2\times10^{-5}$ with no warmup or decay. Models on the random split are trained for 3 epochs.

### Hyperparameter tuning

We compared three learning rates on all six corpora with the subject and body as input. Each model was trained for 5 epochs with a batch size of 8 and a maximum length of 512 tokens. We compared them using validation F1, not test results.

![Validation F1 at each epoch for three learning rates](readme_assets/hyperparameter_tuning.png)

| Learning rate | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Best in 3 epochs | Best in 5 epochs |
|---|---|---|---|---|---|---|---|
| 1e-5 | 0.9898 | 0.9937 | 0.9934 | 0.9945 | 0.9932 | 0.9937 | 0.9945 |
| **2e-5** | 0.9861 | 0.9899 | **0.9945** | 0.9924 | 0.9939 | **0.9945** | **0.9945** |
| 5e-5 | 0.9887 | 0.9889 | 0.9763 | 0.9918 | 0.9478 | 0.9889 | 0.9918 |

The highest learning rate, 5e-5, was unstable: its validation F1 went up and down between epochs and fell to 0.948 by epoch 5. The other two learning rates performed almost equally well, both with a best validation F1 of about 0.9945. However, 2e-5 reached that score after 3 epochs, while 1e-5 needed 4. Training the 2e-5 model for 2 more epochs did not improve its score. Thus, we determined that 2e-5 at 3 epochs gave us the best results with the best time.

## Results

Evaluation metrics used are precision, recall, and F1 score. Precision is the share of emails that are correctly flagged as phishing or spam. Recall is the share of phishing and spam emails that are actually caught by the model. F1 is the harmonic mean of the precision and recall, so it is high only when precision and recall are both high. Low precision means legitimate mail is being blocked, and low recall means harmful mail is passing through.

We found that the correct classification of phishing emails mainly rely on the subject and body. An F1 score of 0.993 was reached for all corpora with the subject and body, and removing stop words lowers this slightly to 0.991. Removing stop words also doubled the number of false negatives (71 versus 35). This could be due to noise, or because DistilBERT is pretrained on natural language that includes stop words. Since the difference in F1 is only about 0.001, we cannot conclude that stop words make a meaningful difference. Table 1 shows the main F1 score results.

**Table 1:** Test-set errors, accuracy, and F1 score of the fine-tuned DistilBERT for each input combination on the random split. FP: legitimate emails flagged as phishing or spam; FN: phishing or spam emails missed.

| Test set | Input | FP | FN | Accuracy | F1 |
|---|---|---|---|---|---|
| All six corpora (11,834 emails) | Subject + body | 51 | 35 | 0.993 | 0.993 |
| All six corpora (11,834 emails) | Subject + body, stop words removed | 31 | 71 | 0.991 | 0.991 |
| Sender subset (6,848 emails) | Sender domain only | 338 | 350 | 0.900 | 0.905 |
| Sender subset (6,848 emails) | Subject + body | 21 | 6 | 0.996 | 0.996 |
| Sender subset (6,848 emails) | Sender domain + subject + body | 11 | 14 | 0.996 | 0.997 |

We also found that training models on a single corpus does not transfer well to emails from other corpora. Within their own corpus, F1 scores ranges from 0.975 to 0.997, but drops between 0.719 and 0.808 when tested on the other five. When trained on all six corpora, the F1 score reaches 0.993, but it doesn't demonstrate how well it would generalize since it includes all corpora. However, we did find that the performance of a model would also depend on the corpus it was trained on rather than the number of emails. The model trained on the largest set CEAS (25,221 emails) had the worst performance, where the Ling model, trained on just 2000 emails, outperforms it. It is also important to note that the direction of the errors also differs depending on the corpora used in training. The CEAS model misses 39% of phishing and spam on the other corpora, with a recall or 0.605, while the Enron and Ling models suffer from a high false positive rate, having very low precision scores. This could be due to the fact that the CEAS data comes from a single challenge in 2008, which only includes a narrow range of what phishing and spam looks like. Table 2 shows the corpus specific results.

**Table 2:** DistilBERT trained on one corpus, tested on that corpus and on the other five. Near-perfect scores on the training corpus drop to 0.72–0.81 F1 on the others.

| Training corpus | Train emails | Same corpus F1 | Other corpora precision | Other corpora recall | Other corpora F1 |
|---|---|---|---|---|---|
| CEAS | 25,221 | 0.997 | 0.888 | 0.605 | 0.719 |
| Enron | 20,591 | 0.994 | 0.615 | 0.992 | 0.759 |
| Ling | 2,000 | 0.985 | 0.668 | 0.897 | 0.766 |
| SpamAssassin | 4,063 | 0.975 | 0.869 | 0.756 | 0.808 |
| All six corpora | 55,254 | 0.993 | – | – | – |

On the sender subset, we found that including the sender domain increases the F1 score from 0.996 to 0.997, which isn't a significant gain. The model trained only on the sender domains seemed to perform well with an accuracy of 0.900 and an F1 score of 0.905. However, when testing on unseen data, it incorrectly flagged 69% or legitimate emails as phishing or spam. Even on domains that appeared with both labels, such as gmail.com, it misses 45% of the phishing and spam emails. This suggests that the model is only memorizing domains rather than learning features, which reflects how the data was structured, having legitimate senders reusing the same domains, while phishers change their domains often. As a result, unfamiliar domains themselves become a strong sign of phishing or spam, so we conclude that including sender’s domain provides no meaningful advantage, and that the subject and body alone gives the most reliable model. Table 3 shows the results of the sender only model.

**Table 3:** Accuracy of the sender-only model on the sender-subset test set, by whether the sender domain appeared in training.

| Sender domain in training | Legitimate | Phishing or spam |
|---|---|---|
| Seen | 0.935 | 0.859 |
| Unseen | 0.307 | 0.951 |

When comparing DistilBERT and TF-IDF, we found that DistilBERT's improvements mainly lies in its higher recall. False negatives were greatly reduced from 481. This is possibly due to DistilBERT being able to capture contextual characteristics that frequency alone has difficulty capturing.

Overall, when comparing DistilBERT and TF-IDF, we can see that DistilBERT's F1 score of 0.9940 is higher than TF-IDF's F1 score of 0.9505. This suggests that DistilBERT seems to perform well given the difficulty of detecting phishing emails, as it can discern certain subtle hidden patterns that the baseline model couldn't. The high F1 score for the baseline model also suggests that the dataset might contain certain obvious patterns that is identifiable through word frequency alone. However, it is important to note that the performance in the cross-corpus experiments suggests that the result of DistilBERT may overestimate the model’s effectiveness, especially on unfamiliar emails that might appear in the real world.

## Ethical Considerations

We have a few main ethical concerns. Firstly, there is the concern of data privacy and and consent. Although our data comes from a public dataset built from exisiting corpora, the Enron corpus is the main concern, since the consent was not given to be used in research. The messages were made public, since the U.S. Federal Energy Regulatory Commission (FERC) released them in 2003 as part of its investigation of Enron. FERC reviewed the release and removed some material after concerns were raised, but many records are still available for our use (since the corpus predates modern privacy expectations). Therefore, we only use the Enron emails, which include both legitimate and phishing or spam messages, to train and test phishing and spam detection. The version in our dataset contains only the subject, body, and label, with no sender or recipient fields, and we do not attempt to identify, profile, or contact any individual.

Another concern is with regards to corpora with sender information. The CEAS, Nazario, Nigerian Fraud, and SpamAssassin corpora all record the sender and recipient addresses. Although these were built from donated messages and public forums, we additionally limited the model input to the sender’s domain, and discarded the display name and recipient.

We also have concerns over deployment and misuse. If the model is deployed, there could be false positives on legitimate mail, such as a job offers, a bank notices, or a government letters, which would harm the recipient. The model also harms senders writers whose non-native phrasing resembles phishing. On the other hand, false negatives lets a phishing email through, and a filter that is believed to be reliable can make the missed message seem more trustworthy than it would have been without the filter. Our corpora are also old, so we expect more missed phishing on modern or language-model-written messages than our results suggest. A deployed model would also need to read the content of private mail, which raises its own privacy concerns. Additionally, attackers can easily use our results as guides to test ways to bypass the filter.

Our model was maily limited by the data, as the corpora are old, and the share of phishing and spam emails are inconsistent across the corpora, resulting in partly confounded labels on the corpora. The sender domain is available for only four of the six corpora, and some addresses in SpamAssassin were replaced with spamassassin.taint.org by its maintainers, which may affect sender-based results. Each configuration was also only trained once with a single seed, so differences of about 0.001 in F1 are due to run-to-run variation. Additionally, the baseline was compared only on the random split, not across corpora. Finally, the model sees only the subject, body, and sender domain, so it cannot use headers or attachments, and it only sees links as text in the body, and it handles only English text up to 512 tokens. Future extensions could include evaluation on newer and LLM-generated phishing, testing with adversarial rewrites, and combining the text with header and URL features, as proposed by Kyaw et al. (2026).

## Authors

- **Eric Gao:** Set up the repository and wrote the initial data preparation script. Ran the stop word experiments, including training the subject + body model on all six corpora. Helped write the final paper.
- **Shiren Lu:** Extended the data preparation with the sender dataset and additional cleaning. Moved the training code into a shared, reusable script, and ran the sender domain experiments and hyperparameter tuning. Helped write the final paper.
- **Jackson Wen:** Wrote the original DistilBERT training notebook. Ran the single-corpus experiments that test how well the model generalizes to other corpora, including different batch sizes, learning rates, and numbers of epochs. Helped write the final paper.
- **Kairui Yang:** Wrote the README. Helped run and record results for the hyperparameter tuning, and worked on the final paper.
- **Wesley Zhang:** Implemented and tuned the TF-IDF and logistic regression baseline and plotted its training curves. Helped write the final paper.
