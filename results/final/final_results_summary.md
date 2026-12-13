# Final Consolidated Results Summary (`N = 36` Real Respondents)

## 1. Dataset Overview & Preprocessing
- **Raw dataset:** `data/real/real_responses.csv` (36 student responses × 40 columns).
- **Cleaned dataset:** `data/real/real_responses_cleaned.csv` (36 × 40, all 1–7 ratings normalized, multiline text preserved, 0 missing values in structured ratings).

## 2. Statistical Analysis (`results/statistics/`)
- **Method:** Paired Wilcoxon signed-rank tests (`LLM - Teacher`) with Holm-Bonferroni correction across 6 dimensions (`N = 36`).
- **Statistically Significant Finding:** **Ease of understanding** (`LLM = 5.167` vs. `Teacher = 3.917`, `Diff = +1.250`, `p_holm = 0.00228`, `r = 0.743`).
- **Descriptive Differences (Not Significant After Holm Correction):**
  - Helpfulness for understanding concepts: `+0.944` (`p_holm = 0.0703`)
  - Clarity of explanation: `+0.917` (`p_holm = 0.0641`)
  - Practical usefulness: `+0.694` (`p_holm = 0.1472`)
  - Accuracy: `+0.556` (`p_holm = 0.2422`)
  - Trustworthiness: `-0.333` (favors Teachers, `p_holm = 0.2422`)

## 3. Sentiment & TF-IDF (`results/sentiment/`)
- **Method:** `distilbert/distilbert-base-uncased-finetuned-sst-2-english` + `TfidfVectorizer(stop_words="english", ngram_range=(1, 2))` on `Q27`, `Q28`, `Q29`.

## 4. Semantic Analysis (`results/semantic/`)
- **Method:** `sentence-transformers/all-MiniLM-L6-v2` (384-d L2-normalized embeddings) + K-Means (`k = 4`) on `89` substantive responses (`19` low-information/gibberish responses separated into `low_info_responses.csv`).
- **Exploratory Themes:**
  - Cluster 0 (`n = 13`, 14.6%): Teacher-focused understanding & usefulness.
  - Cluster 1 (`n = 20`, 22.5%): Direct LLM vs. Teacher comparison.
  - Cluster 2 (`n = 40`, 44.9%): Conceptual understanding & study help.
  - Cluster 3 (`n = 16`, 18.0%): 24/7 availability & anytime access.

## 5. Limitations
- Small sample size (`N = 36`) from a single undergraduate cohort; self-reported perceptions rather than objective grading of explanation quality.
