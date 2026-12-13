import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity


DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def find_open_ended_columns(df):
    """Identify open-ended survey columns (Q27-Q29) and Q16 preference by header prefix."""
    cols = list(df.columns)

    def _first_match(prefix):
        for c in cols:
            if c.startswith(prefix):
                return c
        return None

    return {
        "q16_preference": _first_match("16."),
        "q27_overall_reason": _first_match("27."),
        "q28_llm_situations": _first_match("28."),
        "q29_teacher_situations": _first_match("29."),
    }


def prepare_semantic_responses(df):
    """Extract and clean open-ended responses (Q27-Q29) with anonymized IDs."""
    col_map = find_open_ended_columns(df)
    pref_col = col_map["q16_preference"]

    question_specs = [
        ("q27_overall_reason", "overall_reason", col_map["q27_overall_reason"]),
        ("q28_llm_situations", "llm_advantage", col_map["q28_llm_situations"]),
        ("q29_teacher_situations", "teacher_advantage", col_map["q29_teacher_situations"]),
    ]

    records = []
    skipped_empty = 0

    for idx, row in df.iterrows():
        resp_id = f"R{idx + 1:03d}"
        overall_pref = str(row[pref_col]).strip() if pref_col and pd.notna(row[pref_col]) else "Unknown"

        for q_key, group_label, col_name in question_specs:
            if not col_name:
                continue
            val = row[col_name]
            if pd.isna(val) or not str(val).strip():
                skipped_empty += 1
                continue
            text = " ".join(str(val).split())
            records.append({
                "respondent_id": resp_id,
                "question_key": q_key,
                "group": group_label,
                "overall_preference": overall_pref,
                "text": text,
            })

    out_df = pd.DataFrame(records)
    return out_df, skipped_empty


def generate_embeddings(texts, model_name=DEFAULT_MODEL_NAME):
    """Generate L2-normalized sentence embeddings for a list of texts."""
    if not texts:
        return np.empty((0, 384), dtype=np.float32)

    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_name)
        embeddings = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=np.float32)
    except ImportError:
        import torch
        from transformers import AutoTokenizer, AutoModel

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)
        model.eval()

        encoded = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        with torch.no_grad():
            output = model(**encoded)
            mask = encoded["attention_mask"].unsqueeze(-1).expand(output.last_hidden_state.size()).float()
            summed = torch.sum(output.last_hidden_state * mask, dim=1)
            counts = torch.clamp(mask.sum(dim=1), min=1e-9)
            mean_pooled = summed / counts
            normalized = torch.nn.functional.normalize(mean_pooled, p=2, dim=1)

        return normalized.cpu().numpy().astype(np.float32)


def compute_similarity_analysis(responses_df, embeddings, top_k=10):
    """Compute cosine similarity matrix, top/bottom pairs, and group-level summaries."""
    sim_matrix = cosine_similarity(embeddings)
    n = len(responses_df)

    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            pairs.append({
                "id_1": responses_df.iloc[i]["respondent_id"],
                "group_1": responses_df.iloc[i]["group"],
                "text_1": responses_df.iloc[i]["text"],
                "id_2": responses_df.iloc[j]["respondent_id"],
                "group_2": responses_df.iloc[j]["group"],
                "text_2": responses_df.iloc[j]["text"],
                "cosine_similarity": round(float(sim_matrix[i, j]), 4),
            })

    pairs_df = pd.DataFrame(pairs).sort_values("cosine_similarity", ascending=False).reset_index(drop=True)

    # Group-level mean similarities
    llm_mask = (responses_df["group"] == "llm_advantage").values
    teacher_mask = (responses_df["group"] == "teacher_advantage").values

    def _mean_off_diag(sub_mat):
        if sub_mat.shape[0] < 2:
            return float("nan")
        triu = sub_mat[np.triu_indices_from(sub_mat, k=1)]
        return round(float(np.mean(triu)), 4)

    group_stats = {
        "within_llm_advantage_mean": _mean_off_diag(sim_matrix[np.ix_(llm_mask, llm_mask)]),
        "within_teacher_advantage_mean": _mean_off_diag(sim_matrix[np.ix_(teacher_mask, teacher_mask)]),
        "across_llm_vs_teacher_mean": round(float(np.mean(sim_matrix[np.ix_(llm_mask, teacher_mask)])), 4)
        if llm_mask.any() and teacher_mask.any() else float("nan"),
        "overall_min": round(float(pairs_df["cosine_similarity"].min()), 4) if not pairs_df.empty else float("nan"),
        "overall_max": round(float(pairs_df["cosine_similarity"].max()), 4) if not pairs_df.empty else float("nan"),
        "overall_median": round(float(pairs_df["cosine_similarity"].median()), 4) if not pairs_df.empty else float("nan"),
    }

    return {
        "matrix": sim_matrix,
        "top_pairs": pairs_df.head(top_k),
        "bottom_pairs": pairs_df.tail(top_k).sort_values("cosine_similarity", ascending=True),
        "all_pairs": pairs_df,
        "group_stats": group_stats,
    }


def filter_low_info_responses(responses_df, min_words=3):
    """Separate very short or non-substantive responses without deleting them."""
    word_counts = responses_df["text"].astype(str).str.split().str.len()
    has_alpha = responses_df["text"].astype(str).str.contains(r"[A-Za-z]{2,}", regex=True)
    substantive_mask = (word_counts >= min_words) & has_alpha

    substantive_df = responses_df[substantive_mask].reset_index(drop=True)
    low_info_df = responses_df[~substantive_mask].reset_index(drop=True)
    return substantive_df, low_info_df


def compare_clustering_methods(embeddings, random_state=42):
    """Compare Agglomerative and K-Means configurations using cosine silhouette score."""
    candidates = [
        ("Agglomerative (average, k=4)", AgglomerativeClustering(n_clusters=4, metric="cosine", linkage="average")),
        ("Agglomerative (ward, k=4)", AgglomerativeClustering(n_clusters=4, metric="euclidean", linkage="ward")),
        ("K-Means (k=3)", KMeans(n_clusters=3, random_state=random_state, n_init=10)),
        ("K-Means (k=4)", KMeans(n_clusters=4, random_state=random_state, n_init=10)),
        ("K-Means (k=5)", KMeans(n_clusters=5, random_state=random_state, n_init=10)),
        ("K-Means (k=6)", KMeans(n_clusters=6, random_state=random_state, n_init=10)),
    ]
    rows = []
    for name, model in candidates:
        labels = model.fit_predict(embeddings)
        sil = round(float(silhouette_score(embeddings, labels, metric="cosine")), 4)
        sizes = pd.Series(labels).value_counts().sort_index().to_dict()
        max_pct = round(max(sizes.values()) / len(labels) * 100, 1)
        rows.append({
            "Method": name,
            "Silhouette_Cosine": sil,
            "Largest_Cluster_Pct": max_pct,
            "Cluster_Sizes": str(sizes),
        })
    return pd.DataFrame(rows)


def run_exploratory_clustering(responses_df, embeddings, n_clusters=4, random_state=42):
    """Run K-Means clustering on L2-normalized embeddings and extract themes."""
    n = len(responses_df)
    if n < 4:
        raise ValueError(f"Too few responses ({n}) for exploratory clustering.")

    k = min(n_clusters, max(2, n // 5))
    clustering = KMeans(
        n_clusters=k,
        random_state=random_state,
        n_init=10,
    )
    labels = clustering.fit_predict(embeddings)

    clustered_df = responses_df.copy().reset_index(drop=True)
    clustered_df["cluster_id"] = labels

    # Extract top TF-IDF keywords and representative excerpts per cluster
    theme_rows = []
    for cid in sorted(clustered_df["cluster_id"].unique()):
        sub = clustered_df[clustered_df["cluster_id"] == cid]
        texts = sub["text"].tolist()

        keywords = []
        if len(texts) >= 2:
            vec = TfidfVectorizer(stop_words="english", max_features=5, ngram_range=(1, 2))
            try:
                mat = vec.fit_transform(texts)
                scores = mat.mean(axis=0).A1
                terms = vec.get_feature_names_out()
                keywords = [terms[i] for i in np.argsort(scores)[::-1]]
            except ValueError:
                keywords = []

        # Representative response closest to cluster centroid
        sub_emb = embeddings[sub.index]
        centroid = np.mean(sub_emb, axis=0, keepdims=True)
        sims = cosine_similarity(sub_emb, centroid).ravel()
        rep_text = sub.iloc[int(np.argmax(sims))]["text"]

        theme_rows.append({
            "cluster_id": int(cid),
            "size": int(len(sub)),
            "pct_of_substantive": round(len(sub) / n * 100, 1),
            "group_breakdown": sub["group"].value_counts().to_dict(),
            "top_keywords": ", ".join(keywords) if keywords else "N/A",
            "representative_excerpt": rep_text,
        })

    themes_df = pd.DataFrame(theme_rows)
    return clustered_df, themes_df


def plot_similarity_heatmap(sim_matrix, responses_df, output_path):
    """Plot a cosine similarity heatmap ordered by response group."""
    order = np.argsort(responses_df["group"].values)
    ordered_mat = sim_matrix[np.ix_(order, order)]

    plt.figure(figsize=(9, 7))
    sns.heatmap(ordered_mat, cmap="viridis", vmin=0, vmax=1)
    plt.title("Cosine Similarity Heatmap of Open-Ended Responses (Grouped)")
    plt.xlabel("Response Index (Grouped)")
    plt.ylabel("Response Index (Grouped)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.show()


def plot_cluster_distribution(themes_df, output_path):
    """Plot the number of responses per exploratory semantic cluster."""
    plt.figure(figsize=(8, 4.5))
    plt.bar(themes_df["cluster_id"].astype(str), themes_df["size"], color="#3498db")
    plt.title("Exploratory Semantic Cluster Sizes (Small-Sample Caveat Applies)")
    plt.xlabel("Cluster ID")
    plt.ylabel("Number of Responses")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.show()
