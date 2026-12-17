# From customer reviews to product priorities

Which features of ticketing software draw the most complaints? This [thesis notebook](Thesis_notebook_Final_version.ipynb) analyzes multilingual Capterra reviews. It separates a customer's overall rating from their opinion of a specific feature. A reviewer can give a product five stars and still criticize its notification system.

[Open in Google Colab](https://colab.research.google.com/github/Asmaalabs/Thesis-NLP-Pipeline/blob/main/Thesis_notebook_Final_version.ipynb) · [View the dataset on Kaggle](https://www.kaggle.com/datasets/tobiasbueck/capterra-reviews)

## Findings from the saved notebook

**Customizable Workflows ranked first.** Of the 4,852 cleaned reviews, 43.5% mentioned workflows. Among those mentions, 46.2% were negative. Together these give a priority score of 0.201, or about one negative workflow mention per five reviews. Email Notifications and Alerts followed at 0.153, then Automated Ticket Routing at 0.149.

The score multiplies the share of reviews mentioning a feature by the share of those mentions that are negative. It uses the dataset's annotations directly. It measures how widespread a complaint is in this sample, without estimating severity, engineering cost or business impact.

### Overall sentiment on the held-out reviews

| Classifier | Accuracy | Macro F1 |
| --- | ---: | ---: |
| Logistic regression | 91.7% | 0.501 |
| Linear SVM | 93.6% | 0.414 |

Of 971 test reviews, 908 were positive, 48 neutral and 15 negative. Predicting positive every time would yield 93.5% accuracy. Macro F1 gives each class equal weight, so logistic regression looks stronger on that measure. Its neutral-class F1 was still only 0.163. The small minority classes make these single-split results sensitive to which reviews land in the test set.

## Set up the notebook

1. Open the Colab link above and connect to a Python 3 runtime. A GPU speeds up translation. The notebook selects CUDA when available and otherwise uses the CPU.
2. Before the first import, run this in a new cell in your working copy. The notebook installs some packages later, but imports KaggleHub immediately.

   ~~~python
   %pip install kagglehub pandas numpy matplotlib seaborn langdetect transformers sentencepiece torch scikit-learn
   ~~~

3. Allow network access for the first run. KaggleHub downloads the reviews and Transformers downloads the [NLLB translation model and tokenizer](https://huggingface.co/facebook/nllb-200-distilled-600M). If Kaggle requests authentication, use your own Kaggle account outside the notebook. The Python modules `os` and `re` are built in.

For a local run, open `Thesis_notebook_Final_version.ipynb` in JupyterLab with a Python 3 kernel and run the same installation cell. Package versions and the dataset revision are unpinned, so a fresh run may differ from the saved outputs.

## Input file and schema

The repository contains the notebook and this guide. The first download cell sets `path` to the directory returned by `kagglehub.dataset_download("tobiasbueck/capterra-reviews")`. The loader expects `capterra_reviews.csv` directly inside that directory. To use a local copy, replace the download cell with `path = "./data"` and place the CSV at `./data/capterra_reviews.csv` relative to the kernel's working directory.

Use one row per review and preserve the original column names.

| Field group | Required columns |
| --- | --- |
| Product | `ticket_system` |
| Text | `title`, `overall_text`, `pros_text`, `cons_text` |
| Numeric ratings | `overall_rating`, `ease_of_use`, `customer_service`, `features`, `value_for_money`, `likelihood_to_recommend` |

The ten additional columns below encode **−1** for a negative mention, **0** for no mention and **1** for a positive mention. Each line is one complete CSV header.

~~~text
Ticket Creation and Assignment
Automated Ticket Routing
Status Tracking and Updates
Priority and SLA Management
Customer and Agent Portals
Knowledge Base Integration
Email Notifications and Alerts
Reporting and Analytics
Customizable Workflows
Multi-Channel Support (Email, Chat, Phone)
~~~

## Run order

Run the cells from top to bottom in one session. Later sections reuse the cleaned data, split indices and fitted vectorizer.

1. **Inspect and clean.** Check missing values and rating ranges, drop duplicate rows, combine the four text fields and discard empty reviews. Inspect product and rating distributions.
2. **Prepare multilingual text.** Detect languages and translate supported non-English reviews. Run both translation definitions in order so the later version handles long inputs in chunks. Unmapped languages pass through unchanged. With English-only data, skip the example that selects the first non-English review.
3. **Train overall sentiment models.** Ratings 1–2 map to negative, 3 to neutral and 4–5 to positive. The notebook uses a stratified 80/20 split with seed 42 and fits TF-IDF word unigrams and bigrams on training text.
4. **Evaluate individual features.** Train one logistic regression per feature to detect mentions. For each feature, split just the reviews that mention it to classify positive versus negative sentiment.
5. **Compare roadmap priorities.** Inspect the overall ranking and the final feature-by-platform matrix. A high score identifies a complaint worth investigating with users.

Without the CSV, you can inspect the saved outputs but cannot rebuild the analysis. Without the ten annotation columns, you cannot reproduce the feature models or roadmap rankings. The translation stage also needs downloaded or cached model files.
