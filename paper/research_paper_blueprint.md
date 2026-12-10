# Research Paper Blueprint

> **Document Purpose:** This blueprint defines the complete academic structure, section-by-section drafting guidance, verified repository-aligned methodology, and placeholders for our B.Tech CSE major project paper. It is **not** a finished paper; all results, statistics, and final conclusions remain `[TO BE INSERTED AFTER ANALYSIS]`.

---

## 1. Title and Author Information

**Title:**  
Who Explains Better? A Comparative Study of Student Perceptions of Teacher-Given and LLM-Generated Academic Explanations

**Authors & Affiliations:**
- `[Author 1 Name]` — Department of Computer Science and Engineering, Graphic Era Deemed to be University, Dehradun, India `[Corresponding Author Email: TO BE ADDED]`
- `[Author 2 Name]` — Department of Computer Science and Engineering, Graphic Era Deemed to be University, Dehradun, India
- `[Author 3 Name]` — Department of Computer Science and Engineering, Graphic Era Deemed to be University, Dehradun, India
- `[Author 4 Name]` — Department of Computer Science and Engineering, Graphic Era Deemed to be University, Dehradun, India
- **Supervisor:** `[Supervisor Name, Designation]`, Department of Computer Science and Engineering, Graphic Era Deemed to be University, Dehradun, India

---

## 2. Abstract

`[TO BE FINALIZED AFTER DATA ANALYSIS — Target: 150–250 words]`

- **Background:** Large Language Models (LLMs), particularly ChatGPT, are increasingly used by undergraduate engineering students alongside traditional teacher-led instruction for academic assistance. Understanding how students perceive the quality and utility of LLM-generated explanations relative to teacher-given explanations is essential for higher education.
- **Research Objective:** This study investigates undergraduate engineering students' perceptions of teacher-given versus ChatGPT/LLM-generated academic explanations across perceived accuracy, clarity, conceptual understanding, practical usefulness, ease of understanding, trustworthiness, and task-specific preferences.
- **Methodology:** A cross-sectional, questionnaire-based perception study was conducted using a 40-column Google Forms survey distributed to undergraduate students (`[FINAL SAMPLE SIZE N = ?; preliminary dataset currently has 20 responses]`).
- **Data Analysis Techniques:** Survey data were preprocessed using a custom Python pipeline (`src/data_processing.py`), followed by `[planned/implemented]` descriptive and inferential statistical tests (`src/statistical_analysis.py`) and exploratory NLP analysis—TF-IDF keyword extraction, transformer-based sentiment analysis (`notebooks/02_nlp_analysis.ipynb`), and sentence-embedding semantic similarity (`notebooks/03_semantic_analysis.ipynb`).
- **Main Findings:** `[TO BE INSERTED AFTER DATA ANALYSIS]`
- **Conclusion:** `[TO BE INSERTED AFTER DATA ANALYSIS]`

---

## 3. Keywords

- Large Language Models
- Academic Explanations
- Student Perceptions
- Higher Education
- Human-AI Interaction

---

## 4. Introduction

### 4.1 Background
Large Language Models (LLMs) such as ChatGPT have rapidly entered undergraduate engineering education as on-demand study companions. Students frequently consult LLMs for concept explanations, step-by-step programming help, and writing improvement, while continuing to rely on human instructors for lectures, syllabus-aligned guidance, and doubt resolution.

### 4.2 Problem Statement
Although teacher-provided instruction and LLM-generated explanations now coexist in students' daily academic workflows, students' perceptions of when and why each source is more effective remain under-examined in a structured, dimension-by-dimension manner. Importantly, this study examines **student perceptions**, not objectively graded correctness of teacher versus AI answers.

### 4.3 Research Motivation
Understanding how undergraduate students perceive the strengths and limitations of both sources can inform educators on how to integrate AI tools responsibly and where human instruction remains irreplaceable.

### 4.4 Research Gap
Prior studies have examined general ChatGPT adoption in higher education (`[1]`, `[2]`) and compared student versus teacher attitudes (`[3]`, `[4]`). However, fewer studies combine (a) paired student ratings of **both** teachers and LLMs across six explanation dimensions, (b) task-specific preference mapping across six academic tasks, and (c) NLP-based analysis of open-ended student justifications.

### 4.5 Research Objectives
1. To examine undergraduate engineering students' perceptions of LLM-generated and teacher-provided academic explanations.
2. To compare student ratings of LLMs and teachers across six explanation dimensions: accuracy, clarity, helpfulness for understanding concepts, practical usefulness, ease of understanding, and trustworthiness.
3. To identify which academic tasks students prefer LLMs for versus teachers.
4. To explore factors influencing students' source preferences.
5. To identify recurring themes in open-ended student responses using exploratory NLP techniques.

### 4.6 Research Questions
- **RQ1:** How do undergraduate engineering students perceive the clarity, accuracy, usefulness, and trustworthiness of LLM-generated academic explanations compared with teacher-provided explanations?
- **RQ2:** Which academic tasks do students prefer to use LLMs for, and which do they prefer teacher assistance for?
- **RQ3:** What factors influence students' preferences for LLM-generated explanations and teacher-provided explanations?
- **RQ4:** What recurring themes emerge from students' open-ended responses regarding the strengths and limitations of both sources?

### 4.7 Research Contributions
- A student-centred comparative dataset of paired teacher vs. LLM explanation ratings (`[pending final N]`).
- Task-level preference mapping across six common engineering study tasks.
- Quantitative comparison of perceived explanation dimensions.
- Exploratory NLP analysis (TF-IDF, sentiment, semantic similarity) of open-ended student justifications.

---

## 5. Literature Review

> See `paper/literature_review_matrix.md` for the full bibliographic comparison table of verified sources.

### 5.1 LLMs in Higher Education
Global survey evidence indicates rapid adoption of ChatGPT among university students for study support, driven by accessibility and speed (`[1]`, `[2]`).

### 5.2 AI-Generated Explanations and Student Understanding
Studies highlight that students value generative AI for step-by-step breakdowns and writing assistance, though concerns persist regarding hallucinations, shallow learning, and calibration to prior knowledge (`[2]`).

### 5.3 Teacher-Provided Academic Guidance
Human instructors provide syllabus-specific context, adaptive follow-up, and pedagogical accountability that students continue to value for high-stakes academic tasks (`[3]`, `[4]`).

### 5.4 Student Trust and Perceptions of AI
Students' trust in LLM explanations is moderated by perceived accuracy and ease of use, with lower baseline trust reported when tasks are high-stakes or require deep domain context (`[1]`, `[2]`).

### 5.5 Comparative Studies of Human and AI Assistance
Recent comparative work (`[3]`, `[4]`) contrasts student enthusiasm for immediate AI help with instructor concerns about depth of understanding.

### 5.6 Research Gap and Positioning of Our Study
NLP techniques such as TF-IDF and transformer-based sentiment analysis have been established for analyzing qualitative student feedback (`[5]`, `[6]`, `[7]`). Our study positions itself by combining paired quantitative perception ratings with lightweight NLP on open-ended responses from undergraduate engineering students.

---

## 6. Research Methodology

### 6.1 Research Design
This is a **questionnaire-based, cross-sectional study of student perceptions**. It is **not** a controlled experiment, and teachers are **not** surveyed.

### 6.2 Target Population
Undergraduate engineering students across academic branches and semesters (`[primarily B.Tech CSE in preliminary data]`).

### 6.3 Sampling Method
`[CONFIRM SAMPLING METHOD — e.g., convenience / voluntary self-selection sampling via Google Forms]`

### 6.4 Questionnaire Design
The Google Forms instrument contains **40 columns** (`Timestamp` + 39 survey fields):
- **Consent & Eligibility (Q1–Q2):** Informed consent (`1. Do you agree...`) and age verification (`2. Are you 18 years of age or older?`).
- **Demographics & Usage (Q3–Q6):** Program/semester (`Q3`), LLM usage frequency (`Q4`), teacher help frequency (`Q5`), and LLM familiarity (`Q6`, 1–7 scale).
- **Attitudinal Likert Items (Q7–Q15):** Nine 1–7 Likert items covering accuracy, course context, speed, reasoning, clarity, exam trust, difficult concepts, follow-up doubts, and adaptability.
- **Task-Based Preferences (Q16–Q22):** Overall preference (`Q16`) and six task-specific preferences (`Q17` Concept explanation, `Q18` Step-by-step problem solving, `Q19` Numerical/technical problem solving, `Q20` Course-specific questions, `Q21` Writing improvement, `Q22` Follow-up questions).
- **Reasons for Preferences (Q23–Q24):** Main reasons for preferring ChatGPT/LLMs (`Q23`) and teachers (`Q24`).
- **Comparative Ratings (Q25 & Q26):** Six 1–7 rating dimensions each for ChatGPT/LLMs (`Q25`) and teachers (`Q26`): Accuracy, Clarity of explanation, Helpfulness for understanding concepts, Practical usefulness, Ease of understanding, and Trustworthiness.
- **Open-Ended Questions (Q27–Q29):** Why students prefer LLMs or teachers (`Q27`), situations where LLMs are more useful (`Q28`), and situations where teachers are more useful (`Q29`).

### 6.5 Data Collection
- **Platform:** Google Forms exported to CSV (`data/real/real_responses.csv`).
- **Collection Dates:** `[TO BE INSERTED]`
- **Final Sample Size:** `[TO BE INSERTED — preliminary file has 20 responses]`
- **Eligibility & Exclusions:** `[TO BE INSERTED after final collection]`

### 6.6 Data Preprocessing (Implemented & Verified)
Implemented in `src/data_processing.py` and executed via `notebooks/01_data_processing.ipynb`:
- **CSV Parsing:** `read_survey_csv()` uses `pd.read_csv(..., encoding="utf-8-sig", quotechar='"', doublequote=True)` so quoted multiline responses are preserved as single cells.
- **Text Normalization:** `clean_text()` decodes HTML entities, replaces embedded `\r\n`/`\n`/`\r` with spaces, and collapses extra whitespace while preserving punctuation.
- **Likert & Rating Normalization:** `clean_likert()` normalizes `1`–`7` and labeled ratings (e.g., `7 = Excellent`) to integers `1–7` across Q6, Q7–Q15, Q25 (6 columns), and Q26 (6 columns).
- **Eligibility & Validation:** `validate_survey_structure()` verifies the 40-column schema; consent and age are normalized to `Yes`/`No` without silently dropping rows.

### 6.7 NLP Analysis
- **Implemented (Notebook-level):**
  - `notebooks/02_nlp_analysis.ipynb`: Per-question sentiment analysis (`distilbert/distilbert-base-uncased-finetuned-sst-2-english`) and per-question TF-IDF (`stop_words="english"`, `ngram_range=(1, 2)`) on `Q27`–`Q29`, exporting to `results/sentiment/`. *(Note: `src/sentiment_tfidf.py` is currently empty.)*
  - `notebooks/03_semantic_analysis.ipynb`: Sentence-transformer embeddings and cosine similarity pairs saved in `results/semantic/`. *(Note: `src/semantic_analysis.py` is currently empty; clustering/theme extraction is planned.)*
- **Methodological Caveat:** Sentiment polarity and TF-IDF scores are exploratory indicators of language tone and term salience; they do not independently prove student satisfaction or establish causal themes.

### 6.8 Statistical Analysis (Planned — `src/statistical_analysis.py` & `04_statistical_analysis.ipynb` currently empty)
Candidate methods (final selection depends on sample size and normality/assumption checks):
- Descriptive statistics: frequencies, percentages, mean, median, standard deviation, and IQR.
- Paired comparisons of Q25 (LLM) vs. Q26 (Teacher) ratings: Wilcoxon signed-rank test (for ordinal/non-normal paired data).
- Categorical associations: Chi-square test or Fisher's exact test (for small expected cell counts).

### 6.9 Ethical Considerations
- Participation is voluntary with explicit informed consent (`Q1`) and age >= 18 verification (`Q2`).
- Responses are anonymized prior to analysis; no institutional ethics board approval is claimed unless formally obtained (`[CONFIRM ETHICS STATUS]`).

---

## 7. Results

> **Note:** Synthetic data (`data/synthetic/`) is strictly for pipeline testing and will **never** appear in this section.

### 7.1 Participant Demographics
**Table 1:** Participant distribution by academic program and semester.  
`[RESULTS TO BE INSERTED AFTER ANALYSIS]`

### 7.2 Academic Usage Patterns
**Figure 1:** Frequency of LLM usage (`Q4`). `[PLACEHOLDER]`  
**Figure 2:** Frequency of seeking teacher assistance (`Q5`). `[PLACEHOLDER]`

### 7.3 Student Attitudes
**Table 2:** Descriptive statistics (Mean, SD, Median, IQR) for attitudinal Likert items (`Q7–Q15`).  
`[RESULTS TO BE INSERTED AFTER ANALYSIS]`

### 7.4 Overall Source Preferences
**Figure 3:** Overall preference for academic assistance (`Q16`). `[PLACEHOLDER]`

### 7.5 Academic Task-Based Preferences
**Table 3:** Comparison of student preferences across six academic task categories (`Q17–Q22`).  
`[RESULTS TO BE INSERTED AFTER ANALYSIS]`

### 7.6 Comparative Rating Analysis
**Table 4:** Paired LLM (`Q25`) and Teacher (`Q26`) ratings across six dimensions (Accuracy, Clarity, Conceptual Understanding, Practical Usefulness, Ease of Understanding, Trustworthiness).  
`[RESULTS TO BE INSERTED AFTER ANALYSIS]`

### 7.7 NLP Findings
**Table 5:** Identified themes and representative TF-IDF keywords from `Q27–Q29`.  
`[RESULTS TO BE INSERTED AFTER ANALYSIS]`  
**Figure 4:** TF-IDF keyword/bigram and sentiment distribution plots (`results/sentiment/`). `[PLACEHOLDER]`

### 7.8 Statistical Test Results
**Table 6:** Statistical test name, variables compared, test statistic, p-value, and interpretation.  
`[RESULTS TO BE INSERTED AFTER ANALYSIS]`

---

## 8. Discussion

*(To be written after real-data analysis is complete. Guiding questions for each subsection:)*

- **8.1 Interpretation of Main Findings:** What are the primary patterns in student perceptions of teachers vs. LLMs?
- **8.2 LLMs Versus Teachers Across Academic Tasks:** For which tasks do students prefer LLMs (e.g., speed, coding steps, writing) vs. teachers (e.g., syllabus alignment, complex doubts)?
- **8.3 Perceived Accuracy, Clarity and Trust:** Why do ratings differ (if they do) between clarity/ease and trustworthiness/accuracy?
- **8.4 Relationship with Existing Research:** How do our findings align or contrast with `[1]`–`[4]`?
- **8.5 Implications for Higher Education:** What practical recommendations emerge for engineering educators and students?

---

## 9. Limitations

- **Sample size & scope:** Preliminary dataset has 20 responses; final sample size and single-institution scope may limit generalizability.
- **Sampling method:** `[Confirm convenience/voluntary sampling]` may introduce self-selection bias.
- **Self-reported perceptions:** Ratings reflect subjective student perceptions rather than objective grading of explanation correctness.
- **Rapid LLM evolution:** Student perceptions may shift as LLM capabilities evolve.
- **NLP limitations:** Automated sentiment models (`DistilBERT`) and TF-IDF do not capture full sarcasm, nuance, or domain-specific context.

---

## 10. Conclusion and Future Work

`[TO BE COMPLETED AFTER DATA ANALYSIS]`
- Summary of main findings and answers to RQ1–RQ4.
- Practical implications for undergraduate engineering education.
- Future work: larger multi-institution samples, longitudinal tracking, and objective explanation-quality evaluation.

---

## 11. References (IEEE Provisional Format)

`[1]` PLOS ONE, "Higher education students’ perceptions of ChatGPT: A global study of early reactions," *PLOS ONE*, 2025. doi: `10.1371/journal.pone.0315011`.  
`[2]` *International Journal of Educational Technology in Higher Education*, "Students’ voices on generative AI: Perceptions, benefits, and challenges in higher education," Springer, 2023. doi: `10.1186/s41239-023-00411-8`.  
`[3]` *Computers and Education: Artificial Intelligence*, "Exploring student and teacher perceptions of ChatGPT use in higher education: A Q-Methodology study," Elsevier, 2024. doi: `10.1016/j.caeai.2024.100264`.  
`[4]` *Proceedings of the European Conference on Cognitive Ergonomics*, "ChatGPT in education: Teachers' and students' views," ACM, 2024. doi: `10.1145/3673805.3673828`.  
`[5]` Z. Kastrati, F. Dalipi, A. S. Imran, K. Pireva Nuci, and M. A. Wani, "Sentiment Analysis of Students' Feedback with NLP and Deep Learning: A Systematic Mapping Study," *Applied Sciences*, vol. 11, no. 9, p. 3986, 2021. doi: `10.3390/app11093986`.  
`[6]` J. Kim, D. Kim, and Y. Cho, "Sentiment analysis of students' CQI: A comparative study using Textom and ChatGPT models (3.5 and 4.0)," *Int. J. Innov. Res. Sci. Stud.*, vol. 8, no. 2, pp. 311–320, 2025. doi: `10.53894/ijirss.v8i2.5158`.  
`[7]` P. Mukala, G. Muka, and L. Yamba, "An AI-driven empirical analysis of educational perceptions from the Congolese academic ecosystem using NLP techniques," *Discover Artificial Intelligence*, vol. 6, no. 1, p. 1705, 2026. doi: `10.1007/s44163-026-02675-1`.  

---

## 12. Appendix

- **Appendix A:** Full 40-column Google Forms questionnaire (`Timestamp`, `Q1`–`Q29`).
- **Appendix B:** 1–7 Likert and comparative rating scale definitions.
- **Appendix C:** Additional statistical tables `[TO BE ADDED AFTER ANALYSIS]`.

---

## Research Progress Tracker

| Section | Required work | Current status | Missing information |
|---|---|---|---|
| Introduction | Background and problem | Drafted | Final sample size & verified gap citations |
| Literature Review | Verified academic sources | In progress | Full-text verification of author lists & sample sizes |
| Methodology | Actual study procedure | Drafted | Final collection dates, sampling method confirmation, statistical module |
| Results | Statistical analysis | Not started | All real-data tables, figures, and statistical tests |
| Discussion | Interpretation | Not started | Depends on Results |
| Conclusion | Final findings | Not started | Depends on Results & Discussion |
| References | Verified citations | In progress | Full author/volume/page verification for `[1]`–`[4]` |
