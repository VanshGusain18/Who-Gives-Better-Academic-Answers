import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import pipeline


DEFAULT_SENTIMENT_MODEL = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

OPEN_ENDED_QUESTIONS = {
    "Overall Preference": "27. Why do you prefer ChatGPT/LLMs or teachers for academic help?",
    "ChatGPT Advantages": "28. In what situations do you think ChatGPT/LLMs are more useful than teachers, and why?",
    "Teacher Advantages": "29. In what situations do you think teachers are more useful than ChatGPT/LLMs, and why?",
}


def run_sentiment_analysis(df, questions=None, model_name=DEFAULT_SENTIMENT_MODEL):
    """Run HuggingFace sentiment analysis on open-ended survey questions."""
    questions = questions or OPEN_ENDED_QUESTIONS
    sentiment_model = pipeline("sentiment-analysis", model=model_name)

    df_out = df.copy()
    sentiment_rows = []

    for name, col in questions.items():
        texts = df_out[col].fillna("").astype(str).tolist()
        results = sentiment_model(texts, batch_size=16, truncation=True, max_length=512)

        df_out[f"{name}_Sentiment"] = [r["label"] for r in results]
        df_out[f"{name}_Confidence"] = [r["score"] for r in results]

        counts = df_out[f"{name}_Sentiment"].value_counts()
        pcts = df_out[f"{name}_Sentiment"].value_counts(normalize=True) * 100

        sentiment_rows.append({
            "Category": name,
            "Positive_Count": int(counts.get("POSITIVE", 0)),
            "Negative_Count": int(counts.get("NEGATIVE", 0)),
            "Positive_Pct": round(float(pcts.get("POSITIVE", 0.0)), 2),
            "Negative_Pct": round(float(pcts.get("NEGATIVE", 0.0)), 2),
        })

    return df_out, pd.DataFrame(sentiment_rows)


def plot_sentiment_distribution(sentiment_summary, output_path):
    """Plot and save sentiment percentage distribution across open-ended questions."""
    ax = sentiment_summary.set_index("Category")[["Positive_Pct", "Negative_Pct"]].plot(
        kind="bar", figsize=(9, 5), color=["#2ecc71", "#e74c3c"]
    )
    plt.title("Sentiment Distribution Across Open-Ended Questions (%)")
    plt.ylabel("Percentage of Responses (%)")
    plt.xticks(rotation=15, ha="right")
    plt.legend(["Positive (%)", "Negative (%)"])
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.show()


def run_tfidf_analysis(df, questions=None, top_n=15):
    """Extract top TF-IDF unigrams/bigrams per open-ended question."""
    questions = questions or OPEN_ENDED_QUESTIONS
    all_tfidf = []

    for name, col in questions.items():
        vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=3000,
            ngram_range=(1, 2),
            min_df=2,
        )
        matrix = vectorizer.fit_transform(df[col].fillna("").astype(str))
        words = vectorizer.get_feature_names_out()
        scores = matrix.mean(axis=0).A1

        top_df = (
            pd.DataFrame({"Category": name, "Term": words, "TFIDF_Score": scores})
            .sort_values("TFIDF_Score", ascending=False)
            .head(top_n)
        )
        all_tfidf.append(top_df)

    return pd.concat(all_tfidf, ignore_index=True)


def plot_tfidf_top_terms(tfidf_summary, output_path, questions=None):
    """Plot and save top TF-IDF terms side-by-side for each open-ended question."""
    questions = questions or OPEN_ENDED_QUESTIONS
    fig, axes = plt.subplots(1, len(questions), figsize=(18, 6))
    if len(questions) == 1:
        axes = [axes]

    for ax, name in zip(axes, questions.keys()):
        plot_df = tfidf_summary[tfidf_summary["Category"] == name].sort_values("TFIDF_Score", ascending=True)
        ax.barh(plot_df["Term"], plot_df["TFIDF_Score"], color="#3498db")
        ax.set_title(name)
        ax.set_xlabel("Mean TF-IDF Score")

    plt.suptitle("Top 15 TF-IDF Terms per Question (English Stopwords Removed)", fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.show()
