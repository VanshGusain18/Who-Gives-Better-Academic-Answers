# Who Explains Better? A Comparative Study of Student Perceptions of Teacher-Given and LLM-Generated Academic Explanations

**Authors:** Mohit Bisht, Shivansh Gwari, Vansh Gusain  
**Affiliation:** Department of Computer Science and Engineering, Graphic Era Deemed to be University, Dehradun, Uttarakhand, India  
**Supervisor:** Anita Saroj, Assistant Professor, Department of Computer Science and Engineering  
**Corresponding Author Email:** `[INSERT VERIFIED EMAIL]`

---

## Abstract

Large Language Models (LLMs), particularly ChatGPT, are increasingly used by undergraduate engineering students alongside traditional teacher-led instruction. This exploratory, cross-sectional student-perception study investigates how undergraduate students ($N = 36$) perceive teacher-given versus ChatGPT/LLM-generated academic explanations across six 1--7 rating dimensions, overall source preferences, and three open-ended questions. We integrate paired Wilcoxon signed-rank tests (Holm--Bonferroni corrected), transformer-based sentiment analysis (`distilbert/distilbert-base-uncased-finetuned-sst-2-english`) with TF-IDF keyword extraction, and sentence-embedding semantic clustering (`sentence-transformers/all-MiniLM-L6-v2` with K-Means, $k = 4$). Overall preference (Q16) was divided between ChatGPT/LLM ($18$, $50.0\%$), *Depends on the situation* ($16$, $44.4\%$), and *Both about the same* ($2$, $5.6\%$). Across the six paired rating dimensions, LLMs received higher descriptive means on five dimensions, with a statistically significant difference in **Ease of understanding** (LLM mean $5.167$ vs. Teacher mean $3.917$, $\Delta = +1.250$, $p_{\text{holm}} = 0.00228$, $r = 0.743$). Conversely, **Trustworthiness** slightly favored teachers descriptively ($4.611$ vs. $4.278$, $\Delta = -0.333$, $p_{\text{holm}} = 0.24218$). Sentiment analysis showed $69.44\%$ positive tone for overall preference justifications (Q27), $50.00\%$ for LLM advantages (Q28), and $63.89\%$ for teacher advantages (Q29). K-Means clustering on $89$ substantive open-ended responses surfaced four exploratory themes: conceptual understanding ($44.9\%$), direct LLM--teacher comparison ($22.5\%$), 24/7 availability ($18.0\%$), and teacher-focused guidance ($14.6\%$). These findings reflect self-reported student perceptions rather than objective explanation correctness or causal learning gains.

**Keywords:** Large Language Models, Academic Explanations, Student Perceptions, Higher Education, Human--AI Interaction.

---

## 1. Introduction

Large Language Models (LLMs) such as ChatGPT have rapidly entered undergraduate engineering education as on-demand study companions. Students frequently consult LLMs for concept breakdowns, programming assistance, and writing support, while continuing to rely on human instructors for syllabus-aligned guidance and doubt resolution. Understanding how students perceive the strengths and limitations of both sources is essential for responsible AI integration in higher education.

### 1.1 Problem Statement
Although teacher-provided instruction and LLM-generated explanations coexist in students' daily academic workflows, students' perceptions of when and why each source is more effective remain under-examined in a structured, dimension-by-dimension manner. Crucially, this study investigates **student perceptions**, not objectively graded correctness or causal learning gains.

### 1.2 Research Objectives and Questions
Our objectives are to compare paired student ratings of LLMs and teachers across six explanation dimensions, identify overall source preferences, and analyze open-ended justifications using sentiment and semantic methods. We address four research questions:
- **RQ1:** How do undergraduate engineering students perceive the accuracy, clarity, conceptual helpfulness, practical usefulness, ease of understanding, and trustworthiness of LLM-generated versus teacher-provided explanations?
- **RQ2:** Which source do students prefer overall for academic help?
- **RQ3:** What emotional tone appears in students' written justifications across preference and advantage questions?
- **RQ4:** What recurring semantic themes emerge from students' open-ended responses?

---

## 2. Literature Review and Research Gap

Global survey evidence indicates rapid adoption of ChatGPT among university students driven by accessibility and speed, tempered by concerns regarding factual accuracy and over-reliance [1], [2]. Comparative studies contrasting student and teacher perspectives highlight a tension between student enthusiasm for immediate AI assistance and instructor concerns regarding depth of understanding [3], [4]. In parallel, NLP pipelines combining TF-IDF, transformer sentiment analysis, and topic/theme modeling are well established for analyzing qualitative student feedback [5], [6], [7].

**Research Gap:** While prior work examines general ChatGPT adoption or compares student versus teacher attitudes, fewer studies integrate paired 1--7 perception ratings of *both* teachers and LLMs across six explanation dimensions with sentiment and semantic analysis on the same undergraduate engineering cohort.

---

## 3. Methodology

### 3.1 Study Design and Dataset
We conducted an exploratory, cross-sectional, questionnaire-based perception study using a 40-column Google Forms survey. The final real dataset (`data/real/real_responses_cleaned.csv`) contains **$N = 36$** valid student responses. All $36$ respondents provided informed consent (Q1 = `Yes`) and confirmed age $\ge 18$ (Q2 = `Yes`). Sampling followed `[INSERT CONFIRMED METHOD]`, and institutional ethics approval status is `[INSERT VERIFIED STATUS]`. A separate 200-row synthetic dataset (`data/synthetic/`) was used strictly for pipeline testing and excluded from all research findings.

### 3.2 Data Preprocessing
Raw CSV exports (`data/real/real_responses.csv`) were cleaned via `src/data_processing.py`: quoted multiline responses were preserved as single cells, embedded newlines were normalized to spaces, and 1--7 Likert ratings (e.g., `7 = Excellent`) were parsed into integers across Q6, Q7--Q15, Q25 (LLM), and Q26 (Teacher).

### 3.3 Analytical Pipeline
1. **Statistical Analysis (`src/statistical_analysis.py`):** Paired comparisons of Q25 (LLM) vs. Q26 (Teacher) across six 1--7 dimensions using two-sided Wilcoxon signed-rank tests with rank-biserial effect sizes ($r$) and Holm--Bonferroni correction ($\alpha = 0.05$).
2. **Sentiment & TF-IDF (`src/sentiment_tfidf.py`):** Per-question sentiment classification using `distilbert/distilbert-base-uncased-finetuned-sst-2-english` and TF-IDF (`stop_words="english"`, `ngram_range=(1, 2)`) on Q27--Q29.
3. **Semantic Analysis (`src/semantic_analysis.py`):** Sentence embeddings via `sentence-transformers/all-MiniLM-L6-v2` (384-d, L2-normalized). Of $108$ open-ended responses ($36 \times 3$), $19$ low-information/short entries ($<3$ words or non-alphabetic) were separated into `low_info_responses.csv`, and K-Means ($k = 4$) was applied to the remaining $89$ substantive responses.

---

## 4. Results

### 4.1 Statistical Findings
Overall preference (Q16) was split between **ChatGPT / LLM** ($18$, $50.0\%$), **Depends on the situation** ($16$, $44.4\%$), and **Both about the same** ($2$, $5.6\%$). Table 1 summarizes the paired 1--7 ratings ($N = 36$). Only **Ease of understanding** showed a statistically significant difference after Holm--Bonferroni correction ($p_{\text{holm}} = 0.00228$, $r = 0.743$). **Trustworthiness** was the only dimension where teachers scored higher descriptively ($4.611$ vs. $4.278$, $p_{\text{holm}} = 0.24218$).

**Table 1:** Paired Comparison of LLM vs. Teacher Ratings ($N = 36$, Wilcoxon Signed-Rank)

| Dimension | LLM Mean | Teacher Mean | Mean Diff (`LLM - Teacher`) | $p$-value | $p_{\text{holm}}$ | Effect Size ($r$) | Significant ($\alpha=0.05$) |
|---|---:|---:|---:|---:|---:|---:|:---:|
| Accuracy | 4.833 | 4.278 | +0.556 | 0.12109 | 0.24218 | 0.338 | No |
| Clarity of explanation | 5.167 | 4.250 | +0.917 | 0.01281 | 0.06405 | 0.557 | No |
| Helpfulness for understanding concepts | 5.361 | 4.417 | +0.944 | 0.01758 | 0.07032 | 0.547 | No |
| Practical usefulness | 4.944 | 4.250 | +0.694 | 0.04907 | 0.14721 | 0.433 | No |
| **Ease of understanding** | **5.167** | **3.917** | **+1.250** | **0.00038** | **0.00228** | **0.743** | **Yes** |
| Trustworthiness | 4.278 | 4.611 | -0.333 | 0.18494 | 0.24218 | 0.283 | No |

### 4.2 Sentiment Analysis Findings
Table 2 reports sentiment polarity across Q27--Q29 ($N = 36$ per question). Note that sentiment polarity reflects emotional tone, not preference for LLMs—students also expressed positive sentiment when describing teacher advantages.

**Table 2:** Per-Question Sentiment Distribution (`distilbert-base-uncased-finetuned-sst-2-english`, $N = 36$)

| Question Category | Positive Count | Negative Count | Positive (%) | Negative (%) |
|---|---:|---:|---:|---:|
| Overall Preference (Q27) | 25 | 11 | 69.44% | 30.56% |
| ChatGPT Advantages (Q28) | 18 | 18 | 50.00% | 50.00% |
| Teacher Advantages (Q29) | 23 | 13 | 63.89% | 36.11% |

### 4.3 Semantic Analysis Findings
Exploratory K-Means ($k = 4$) on the $89$ substantive responses (out of $108$ total) yielded four themes (Table 3). Because respondents answered up to three questions each, cluster counts represent **substantive responses** ($89$), not independent students.

**Table 3:** Exploratory Semantic Themes (K-Means, $k = 4$, $N = 89$ Substantive Responses)

| Cluster | Interpreted Theme | Count | % of Substantive | Top TF-IDF Keywords |
|---:|---|---:|---:|---|
| 0 | Teacher-Focused Guidance & Understanding | 13 | 14.6% | `teachers, understand, useful, teachers useful, better` |
| 1 | Direct LLM vs. Teacher Comparison | 20 | 22.5% | `llms, teacher, llm, chatgpt, prefer` |
| 2 | Conceptual Understanding & Study Help | 40 | 44.9% | `understanding, concept, need, understand, help` |
| 3 | 24/7 Availability & Anytime Access | 16 | 18.0% | `available, multiple, anytime, chatgpt, available anytime` |

---

## 5. Integrated Discussion

Integrating all three analyses reveals a coherent pattern: students rate LLMs significantly higher on **Ease of understanding** ($\Delta = +1.250$, $p_{\text{holm}} = 0.00228$), which aligns with the semantic theme of **24/7 availability and anytime access** ($18.0\%$ of substantive responses). At the same time, **Trustworthiness** slightly favors teachers descriptively ($\Delta = -0.333$), consistent with positive sentiment toward teacher advantages ($63.89\%$) and the teacher-guidance theme ($14.6\%$). Nearly half of respondents ($44.4\%$) report that their preference depends on the situation, supporting a complementary rather than replacement role for LLMs in engineering education.

---

## 6. Limitations

1. **Small sample size ($N = 36$):** Limits statistical power (several medium-to-large descriptive differences were non-significant after Holm correction) and generalizability.
2. **Sampling & self-report:** `[INSERT CONFIRMED METHOD]` and self-reported ratings reflect subjective perceptions rather than objective explanation accuracy or learning gains.
3. **Sentiment model:** `DistilBERT` was applied without domain-specific fine-tuning or labeled ground-truth accuracy evaluation.
4. **Exploratory clustering:** K-Means clusters on $89$ responses from $36$ students are exploratory and not independent student counts.

---

## 7. Conclusion and Future Work

Undergraduate engineering students perceive ChatGPT/LLMs as significantly easier to understand than teacher-given explanations, while continuing to value teachers for trustworthiness and course-specific guidance. Future work should expand the sample across multiple institutions, incorporate objective learning-outcome measures, and evaluate domain-adapted sentiment models.

---

## References

[1] *PLOS ONE*, "Higher education students' perceptions of ChatGPT: A global study of early reactions," *PLOS ONE*, 2025. doi: `10.1371/journal.pone.0315011`.  
[2] *International Journal of Educational Technology in Higher Education*, "Students' voices on generative AI: Perceptions, benefits, and challenges in higher education," Springer, 2023. doi: `10.1186/s41239-023-00411-8`.  
[3] *Computers and Education: Artificial Intelligence*, "Exploring student and teacher perceptions of ChatGPT use in higher education: A Q-Methodology study," Elsevier, 2024. doi: `10.1016/j.caeai.2024.100264`.  
[4] *Proceedings of the European Conference on Cognitive Ergonomics*, "ChatGPT in education: Teachers' and students' views," ACM, 2024. doi: `10.1145/3673805.3673828`.  
[5] Z. Kastrati, F. Dalipi, A. S. Imran, K. Pireva Nuci, and M. A. Wani, "Sentiment Analysis of Students' Feedback with NLP and Deep Learning: A Systematic Mapping Study," *Applied Sciences*, vol. 11, no. 9, p. 3986, 2021. doi: `10.3390/app11093986`.  
[6] J. Kim, D. Kim, and Y. Cho, "Sentiment analysis of students' CQI: A comparative study using Textom and ChatGPT models (3.5 and 4.0)," *International Journal of Innovative Research and Scientific Studies*, vol. 8, no. 2, pp. 311--320, 2025. doi: `10.53894/ijirss.v8i2.5158`.  
[7] P. Mukala, G. Muka, and L. Yamba, "An AI-driven empirical analysis of educational perceptions from the Congolese academic ecosystem using NLP techniques," *Discover Artificial Intelligence*, vol. 6, no. 1, p. 1705, 2026. doi: `10.1007/s44163-026-02675-1`.
