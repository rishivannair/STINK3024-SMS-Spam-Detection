# SMS Spam Detection: Comparative Study of Classical and Deep Learning Models

**Google Colab Notebooks:** [Full Code Notebook](https://colab.research.google.com/drive/1dwjM6omUYV4goqT5nA0dLFZFUTycEWQq?usp=sharing) | [Extra Analysis Notebook](https://colab.research.google.com/drive/1G3nAQOJCmMl_YBhFlaX29oqQ4gOex3iw?usp=sharing)

### Team Members
| Name | Matric Number |
| :--- | :--- |
| Rishivan Nair Chandrakumar | 307663 |
| Nur Syiefa Ummairah Binti Zaidi | 304851 |
| Khaireen Adlina binti Hassan Khairullah | 306788 |

---

## Model Benchmark Summary

| Rank | Model | Approach | Accuracy | Recall (95% Wilson CI) | Precision | F1-Score | ROC-AUC | PR-AUC |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **Linear SVM (Recommended)** | TF-IDF (1–2 grams, 3k terms) + 3 scaled structural features (`C=1`) | **99.0%** | 0.923 (0.878–0.953) | **0.995** | 0.958 | **0.997** | **0.988** |
| **2** | **BERT (`bert-base-uncased`)** | WordPiece tokenized raw text, AdamW fine-tuning (best epoch: 1) | **99.0%** | **0.949 (0.909–0.972)** | 0.974 | **0.961** | 0.992 | 0.983 |
| **3** | **Logistic Regression** | TF-IDF (unigrams, 3k terms) + 3 scaled structural features (`C=100`) | 98.8% | 0.923 (0.878–0.953) | 0.984 | 0.953 | **0.997** | 0.987 |
| **4** | **Multinomial Naive Bayes** | TF-IDF (unigrams, 3k terms) + 3 scaled structural features (`alpha=0.3`) | 98.6% | 0.898 (0.848–0.933) | 0.989 | 0.941 | 0.996 | 0.983 |
| **5** | **1D CNN** | Embedding (64) + Conv1D (64 filters, k=3) + GlobalMaxPool (best epoch: 8) | 98.0% | 0.934 (0.890–0.961) | 0.910 | 0.922 | 0.992 | 0.972 |

*Note: Evaluated on the identical, leakage-free stratified test set (n = 1,552 unique messages: 1,356 ham, 196 spam). Majority baseline accuracy = 87.4% (F1 = 0.000).*

---

## What We Learned From the Five Models

* **Linear SVM (`99.0%` acc, `0.958` F1) is the best overall and safest deployment model:** It achieved the highest precision (`0.995`), ROC-AUC (`0.997`), and PR-AUC (`0.988`), wrongly blocking only **1 out of 1,356** legitimate messages (0.07% FPR) while training in just **0.10 seconds**.
* **BERT (`99.0%` acc, `0.961` F1) edges ahead on spam recall, but at massive compute cost:** Fine-tuning `bert-base-uncased` caught the most spam (only 10 missed vs. 15 for SVM), yet its 95% confidence intervals overlap with Linear SVM—and it took **~1,300× longer to train** (131.1s vs. 0.10s) and **~340× slower to predict**.
* **Logistic Regression (`98.8%`) and Naive Bayes (`98.6%`) stay right behind:** Simple linear baselines with well-tuned TF-IDF and 3 lightweight structural features beat a neural network trained from scratch while running in under 0.1 seconds.
* **From-scratch 1D CNN falls short of transfer learning and linear models (`98.0%`, `0.922` F1):** Without pretrained language representations, the shallow CNN struggled with false alarms—blocking **18 legitimate messages** (1.33% FPR), the highest error rate of all five models.
* **Every model faced the same imbalance bottleneck:** With only 12.63% spam in the deduplicated dataset (653 of 5,171 unique messages), accuracy alone hides errors—comparing precision, recall, and false-positive counts is critical for real-world filtering.

*(Drag and drop your confusion matrix, ROC/PR curves, and learning curves PNGs here)*

---

## Model Interpretability (Linear SVM Coefficients & SHAP)

High accuracy means little in spam filtering if a model cheats by latching onto dataset quirks instead of real spam signals. To verify what drives predictions:

* **SHAP Feature Importance:** `digit_count` is by far the single strongest spam indicator (mean |SHAP| = **0.341**), followed closely by classic promotional and urgent-action terms (e.g., *call*, *free*, *txt*, *claim*, *prize*, *stop*).
* **Decision Boundary Check:** Linear SVM coefficients cleanly separate ham from spam without needing deep non-linear layers, confirming why a fast linear model rivals a transformer on short SMS text.

*(Drag and drop your SVM coefficients plot, SHAP summary plot, and SHAP example plots here)*

---

## Follow-Up Findings & Error Analysis

After completing the main benchmark, two targeted checks uncovered important real-world caveats:

1. **The Dataset Artefact Shortcut (`<#>` placeholders):**
   * Inspecting top ham-indicative features revealed HTML-escaped `<#>` placeholders appearing in **224 ham messages and 0 spam messages**.
   * **Why it matters:** Models partially rely on this formatting quirk to recognize legitimate messages. Deploying these models on modern, real-world SMS streams requires stripping artefacts and re-evaluating on newer, multilingual corpora.
2. **Decision Threshold Trade-off (Recall vs. False Positives):**
   * Lowering the Linear SVM decision threshold catches more spam, but every small gain in recall sharply increases the number of legitimate messages blocked. Keeping the default threshold prioritizes protecting genuine user messages (only 1 FP in 1,356).

*(Drag and drop your threshold analysis plot here)*

---

## Notebooks

| # | Notebook | Description | Link |
| :-: | :--- | :--- | :---: |
| 01 | `STINK3024_Group8_SMS_Spam.ipynb` | Full end-to-end pipeline: deduplication, EDA, TF-IDF + structural features, tuning & evaluation of all 5 models (NB, LR, Linear SVM, 1D CNN, BERT) | [Open in Colab](https://colab.research.google.com/drive/1dwjM6omUYV4goqT5nA0dLFZFUTycEWQq?usp=sharing) |
| 02 | `assignment3_extra_analysis.ipynb` | Interpretability & follow-up analysis: SHAP summary/examples, SVM coefficients, 95% Wilson CIs, and threshold trade-off plots | [Open in Colab](https://colab.research.google.com/drive/1G3nAQOJCmMl_YBhFlaX29oqQ4gOex3iw?usp=sharing) |
