# Final-Project-By-Harsh-Guvi-
 
# Intelligent Customer Support Ticket System

**NLP-Based Intent Classification, Priority Detection, Response Generation, and Response-Time Prediction**

> **Status:** Educational capstone prototype. All four modeling baselines were implemented and saved. The models are **not production-ready**. Results below are from the project notebook runs; they have not been independently reproduced in this README draft.

## Project overview

This project uses the **Customer Support on Twitter** dataset (`twcs.csv`) to explore four connected customer-support tasks:

1. **Intent classification (PS-1):** Route messages to Billing, Technical, Account, Complaint, or General.
2. **Priority classification (PS-2):** Predict Low, Medium, or High priority.
3. **Response generation (PS-3):** Produce a suggested first-draft reply using an LSTM encoder-decoder model, **subject to human review**.
4. **Response-time prediction (PS-4):** Estimate minutes until a company's first direct reply, when the support company is known.

The goal is a reproducible learning pipeline, not a deployed autonomous customer-support service.

## Dataset and preparation

- **Source:** Customer Support on Twitter, supplied as `twcs.csv`.
- **Raw records:** 2,811,774 tweets with seven source columns: `tweet_id`, `author_id`, `inbound`, `created_at`, `text`, `response_tweet_id`, `in_response_to_tweet_id`.
- **Inbound customer tweets:** 1,537,843; **outbound company tweets:** 1,273,931.
- **Intent/priority development sample:** 50,000 inbound tweets; **49,262** remained after text cleaning and removing unusable cleaned text.
- **Thread reconstruction:** 1,261,888 direct customer-to-company reply pairs; **1,164,365** unique customer tweets paired with their earliest direct company reply.
- **Response-time regression data:** **1,125,187** first-reply pairs with response time between 0 and 1,440 minutes; **39,178** longer pairs excluded from this baseline.
- **Response-generation development data:** **30,000** filtered pairs, split into **24,003 training**, **2,998 validation**, and **2,999 test** pairs using normalized customer-query groups.

Classification text was normalized for TF-IDF. For priority labeling, original punctuation/capitalization and VADER sentiment were also examined. For response generation, cleaning preserved more natural-language punctuation and contractions. Conversation pairs were constructed using `in_response_to_tweet_id` linked to a customer `tweet_id`.

## Methods and results

### PS-1: Intent classification

- **Labels:** Billing, Technical, Account, Complaint, General.
- **Weak supervision:** 26 Snorkel labeling functions; a `LabelModel` combined rule votes into silver labels. An updated technical-device rule reduced broad keyword matches.
- **Version 3 rule coverage:** 9,946 of 49,262 tweets (**20.19%**); conflict rate among covered tweets **9.15%**.
- **Training selection:** Candidate silver labels with model confidence >= 0.40, excluding reserved gold-review tweet IDs; **8,691** examples, split **6,952 training / 1,739 validation**.
- **Model:** TF-IDF (unigrams/bigrams) + class-balanced Logistic Regression.
- **Silver-label validation:** Accuracy **96.32%**; macro F1 **95.90%**.
- **Human-reviewed evaluation:** **280** labeled records; accuracy **59.29%**; macro precision **59.26%**; macro recall **63.44%**; macro F1 **59.18%**.
- **Saved model:** `models/intent_tfidf_logistic_regression_v3.joblib`.

**Interpretation:** The 96.32% figure measures agreement with *Snorkel-generated silver labels*, **not independently verified accuracy**. The 280-record human-reviewed set includes some labels revised after inspecting model disagreements, so its 59.29% result is **not a fully independent blind gold-set estimate**. The original project brief recommends 300-500 independently hand-labeled examples; this work falls short of that target. General had the weakest F1 on the 280-record review (**42.11%**).

### PS-2: Priority classification

- **Labels:** Low, Medium, High.
- **Label engineering:** Heuristic combination of urgency keywords, VADER sentiment, exclamation marks, and uppercase words.
- **Heuristic label distribution:** Low **33,642** (68.29%); Medium **14,240** (28.91%); High **1,380** (2.80%).
- **Train/validation split after reserved-ID exclusion:** **39,009 / 9,753**.
- **Model:** TF-IDF + class-balanced Logistic Regression.
- **Heuristic-label validation:** Accuracy **73.35%**; macro F1 **62.72%**; **High-priority recall 59.48%**.
- **Saved model:** `models/priority_tfidf_logistic_regression_v1.joblib`.

**Interpretation:** These scores measure agreement with *rule-generated priority labels*, not human-verified urgency. The model can under-prioritize genuine incidents. A human-labeled priority evaluation, especially for High-priority recall, remains outstanding. Do not use this model alone for safety- or security-critical escalation.

### PS-3: Automated response generation

- **Data:** 30,000 filtered customer-company pairs, with group-based train/validation/test splitting.
- **Model:** LSTM encoder-decoder with separate 15,000-token encoder and decoder vocabularies, 128-dimensional embeddings, 128 LSTM units, and padding-masked sparse categorical cross-entropy.
- **Training:** Up to 10 epochs with early stopping and checkpointing; best checkpoint saved.
- **Evaluation:** Test loss **3.7344** in the first recorded evaluation; token-normalized test perplexity **49.7624**; average sentence BLEU **0.0128** and average ROUGE-L F1 **0.1374** on **100** sampled test examples.
- **Saved evaluation export:** A later report displayed test loss **3.7378** and perplexity **49.9926**; this small difference should be retained as a run-to-run/reporting discrepancy rather than silently combined with the earlier run.
- **Saved artifacts:** `models/seq2seq_lstm_best.keras`, `models/seq2seq_encoder_tokenizer.pkl`, `models/seq2seq_decoder_tokenizer.pkl`, `models/seq2seq_config.json`.

**Qualitative limitation:** Responses are often generic or off-topic. For example, a missing-order question produced an answer about internet services and requested account/phone details. **Generated responses must be reviewed and edited by a human agent; do not automatically send them or solicit sensitive information based on the model output.** BLEU/ROUGE are reference-overlap metrics, not direct measures of helpfulness or factual accuracy.

### PS-4: Response-time regression

- **Target:** Minutes from an inbound customer tweet to its earliest direct outbound company reply.
- **Modeling subset:** Replies within **24 hours** only.
- **Features:** Message length, word count, UTC hour, weekday, weekend flag, urgency-keyword flag, and (for improved models) `company_id`.
- **Experiment:** 100,000-row reproducible sample, **80,000 training / 20,000 validation**.

| Model | MAE (minutes) | RMSE (minutes) | R² |
|---|---:|---:|---:|
| Linear Regression | 129.37 | 215.55 | 0.0050 |
| Random Forest | 129.39 | 215.94 | 0.0013 |
| Random Forest + Company | 96.36 | 177.69 | 0.3238 |
| **Gradient Boosting + Company** | **86.13** | **165.82** | **0.4111** |

- **Selected saved model:** `models/response_time_gradient_boosting_company_v1.joblib`.
- **Additional saved comparison:** `models/response_time_random_forest_company_v1.joblib`.

**Interpretation:** The best validation MAE was approximately **86 minutes**, and R² was **0.4111**. The model assumes the **support company is already known** at prediction time. Because training excluded replies over 24 hours, it is not validated for longer delays, all SLA breaches, or unobserved tickets that received no reply. The sample and random split may also share company/time patterns; future evaluation should include temporal holdouts and unseen-company testing.

## Notebook workflow

Run notebooks in order when rebuilding from raw data:

1. `01_data_exploration.ipynb`: Explore and sample inbound tweets.
2. `02_text_preprocessing.ipynb`: Clean text and save the development dataset.
3. `03_snorkel_intent_labeling.ipynb`: Create and analyze weak labels.
4. `04_intent_classification.ipynb`: Train and evaluate intent baseline.
5. `05_priority_classification.ipynb`: Engineer priority labels and train baseline.
6. `06_thread_pairing.ipynb`: Reconstruct direct customer-company pairs and first replies.
7. `07_response_time_regression.ipynb`: Train and compare regression models.
8. `08_response_generation.ipynb`: Train and evaluate LSTM Seq2Seq.
9. `09_gold_label_evaluation.ipynb`: Audit human-reviewed intent labels.
10. `10_model_verification.ipynb`: Reload and smoke-test saved models and tokenizers.

These notebooks were developed interactively; **verify their cell order and local paths before claiming a clean end-to-end rerun**.

## Project layout

```text
intelligent-ticket-system/
├── data/
│   ├── raw/twcs.csv
│   ├── processed/
│   │   ├── inbound_sample_50000_cleaned.csv
│   │   ├── intent_label_model_predictions_v3.csv
│   │   ├── priority_labeled_dataset.csv
│   │   ├── customer_company_first_reply_pairs.csv
│   │   ├── customer_company_regression_24h.csv
│   │   └── seq2seq_development_30000.csv
│   └── labeling/
│       ├── intent_gold_manual_review.csv
│       ├── intent_gold_disagreement_review.csv
│       └── intent_gold_reviewed_v2.csv
├── notebooks/                   # 01 through 10
├── models/                      # Saved .joblib, .keras, .pkl, and JSON artifacts
├── reports/
│   ├── seq2seq_evaluation_metrics.csv
│   └── seq2seq_generated_response_evaluation.csv
├── src/                         # Starter modular scripts, where used
├── requirements.txt
└── README.md
```

*The tree lists expected project artifacts from the notebook work; confirm local filenames and paths before submission. Large raw/processed CSVs and model binaries should not be committed to Git indiscriminately.*

## Setup and usage

1. Create and activate a Python virtual environment from the project root.
2. Install the packages required by the notebooks, including `pandas`, `numpy`, `scikit-learn`, `snorkel`, `nltk`, `tensorflow`, `rouge-score`, `matplotlib`, `seaborn`, `joblib`, and Jupyter. The existing `requirements.txt` should be reconciled with the actual notebook environment and pinned versions before a reproducibility claim.
3. Place the original `twcs.csv` in `data/raw/` if rebuilding the datasets.
4. Open Jupyter and run the notebooks in sequence, or load the saved models directly for inference.
5. For saved classification pipelines, use `joblib.load(...)` and call `.predict()` with appropriately cleaned customer text.
6. For response-time prediction, supply all seven features expected by the saved company-aware pipeline; **company_id must be known**.
7. For Seq2Seq inference, load the `.keras` model, both **trusted** tokenizer pickle files, and `seq2seq_config.json`; recreate encoder/decoder inference models as shown in Notebook 10.

> **Security:** Never load untrusted pickle/joblib artifacts. Do not publish raw tweets containing personal or contact details without appropriate review. Never treat generated replies as approved customer communications.

## Saved-model verification

Notebook 10 confirmed:

- All seven core model/tokenizer/configuration artifacts existed.
- Intent and priority models loaded and produced labels from their expected categories.
- The company-aware response-time model loaded and returned a finite, nonnegative example prediction (**70.33 minutes** for an illustrative `comcastcares` ticket).
- Seq2Seq model, tokenizers, vocabulary sizes, and start/end token IDs matched the saved configuration.
- Reloaded Seq2Seq inference generated a response without retraining.

These are **artifact and functionality checks**, not proof of production accuracy or safety.

## Limitations and outstanding work

1. **Weak-label dependence:** Intent and priority models were trained on automatically engineered labels. High agreement with those labels is not independent ground-truth accuracy.
2. **Gold-set quality:** Only 280 human-reviewed intent examples were used in the latest reported evaluation, below the brief's 300-500 recommendation. Some original labels were revised after model predictions were visible, introducing possible review bias.
3. **Class ambiguity:** Tweets can combine billing, account, technical, and complaint intents. Short or context-dependent tweets are difficult to classify from one message alone.
4. **Priority safety:** High-priority recall against heuristic labels was 59.48%; independent priority annotations and escalation safeguards are still needed.
5. **Response generation:** The LSTM frequently produces generic or irrelevant replies and may request sensitive information. Keep a mandatory human-in-the-loop review step.
6. **Response-time scope:** Predictions assume known company identity and are trained on first replies within 24 hours, excluding nonresponses and longer delays. Do not present them as unconditional SLA forecasts.
7. **Reproducibility:** Full clean-environment rerun, dependency version pinning, cross-validation, and temporal/out-of-company holdout testing remain future work.
8. **Optional demo:** A Streamlit interface is not required for the baseline deliverables and has not been represented here as complete.

## Suggested future improvements

- Collect a fresh, blinded and independently labeled gold set for both intent and priority.
- Compare calibrated weak labels with alternative supervision strategies and inspect per-class errors.
- Add company-aware or retrieval-grounded response drafting with safe templates, content checks, and agent approval.
- Add attention or stronger sequence models only after improving response-pair quality.
- Validate response-time models on future time periods and include long-delay/nonresponse outcomes.
- Build an optional Streamlit demonstration after the evaluation limitations are documented.

## References

- Project specification: `Intelligent_Customer_Support_Ticket_System_Final_Project.docx` (provided with the project).
- Dataset: **Customer Support on Twitter** (`twcs.csv`), as linked in the project specification.
- Experiment evidence: notebooks `01`-`10`, saved artifacts in `models/`, and reports in `reports/`.

---

**Submission note:** This README records the completed educational baselines and their observed metrics, including their limitations. It does **not** claim that the system meets production service levels or that the human-reviewed labels constitute a fully independent gold evaluation.
