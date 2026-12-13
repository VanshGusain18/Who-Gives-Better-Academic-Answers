import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon


DIMENSIONS = [
    "Accuracy",
    "Clarity of explanation",
    "Helpfulness for understanding concepts",
    "Practical usefulness",
    "Ease of understanding",
    "Trustworthiness",
]


def get_statistical_columns(df):
    """Identify structured survey columns by header prefix."""
    cols = list(df.columns)

    def _find_prefix(prefix):
        return [c for c in cols if c.startswith(prefix)]

    q25_map = {}
    q26_map = {}
    for c in cols:
        if c.startswith("25."):
            m = re.search(r"\[(.+?)\]", c)
            if m:
                q25_map[m.group(1).strip()] = c
        elif c.startswith("26."):
            m = re.search(r"\[(.+?)\]", c)
            if m:
                q26_map[m.group(1).strip()] = c

    return {
        "q4_llm_freq": _find_prefix("4.")[0] if _find_prefix("4.") else None,
        "q5_teacher_freq": _find_prefix("5.")[0] if _find_prefix("5.") else None,
        "q6_familiarity": _find_prefix("6.")[0] if _find_prefix("6.") else None,
        "q7_to_q15_attitudes": [c for i in range(7, 16) for c in _find_prefix(f"{i}.")],
        "q16_overall_pref": _find_prefix("16.")[0] if _find_prefix("16.") else None,
        "q17_to_q22_tasks": [c for i in range(17, 23) for c in _find_prefix(f"{i}.")],
        "q25_llm": q25_map,
        "q26_teacher": q26_map,
    }


def compute_rating_frequencies(df, col_map):
    """Compute 1-7 frequency and percentage distributions for all 6 LLM and Teacher dimensions."""
    rows = []
    for dim in DIMENSIONS:
        for source, mapping in [("LLM", col_map["q25_llm"]), ("Teacher", col_map["q26_teacher"])]:
            col = mapping.get(dim)
            if not col:
                continue
            vals = pd.to_numeric(df[col], errors="coerce").dropna().astype(int)
            n = len(vals)
            counts = vals.value_counts().to_dict()
            row = {"Dimension": dim, "Source": source, "Valid_N": n}
            for score in range(1, 8):
                cnt = int(counts.get(score, 0))
                row[f"Rating_{score}_Count"] = cnt
                row[f"Rating_{score}_Pct"] = round((cnt / n) * 100, 1) if n > 0 else 0.0
            rows.append(row)
    return pd.DataFrame(rows)


def compute_paired_comparison(df, col_map):
    """Compare paired 1-7 LLM vs Teacher ratings across the 6 dimensions."""
    rows = []
    for dim in DIMENSIONS:
        llm_col = col_map["q25_llm"].get(dim)
        tch_col = col_map["q26_teacher"].get(dim)
        if not llm_col or not tch_col:
            continue

        llm = pd.to_numeric(df[llm_col], errors="coerce")
        tch = pd.to_numeric(df[tch_col], errors="coerce")
        valid = pd.DataFrame({"llm": llm, "tch": tch}).dropna()
        diff = valid["llm"] - valid["tch"]

        rows.append({
            "Dimension": dim,
            "Valid_N": int(len(valid)),
            "LLM_Mean": round(float(valid["llm"].mean()), 3),
            "LLM_SD": round(float(valid["llm"].std(ddof=1)), 3),
            "LLM_Median": round(float(valid["llm"].median()), 2),
            "LLM_IQR": round(float(valid["llm"].quantile(0.75) - valid["llm"].quantile(0.25)), 2),
            "Teacher_Mean": round(float(valid["tch"].mean()), 3),
            "Teacher_SD": round(float(valid["tch"].std(ddof=1)), 3),
            "Teacher_Median": round(float(valid["tch"].median()), 2),
            "Teacher_IQR": round(float(valid["tch"].quantile(0.75) - valid["tch"].quantile(0.25)), 2),
            "Mean_Difference": round(float(diff.mean()), 3),
            "Median_Difference": round(float(diff.median()), 2),
            "Higher_Mean_Source": "LLM" if diff.mean() > 0 else ("Teacher" if diff.mean() < 0 else "Equal"),
        })
    return pd.DataFrame(rows)


def run_paired_wilcoxon_tests(df, col_map):
    """Run paired Wilcoxon signed-rank tests with Holm-Bonferroni correction across 6 dimensions."""
    raw_results = []
    for dim in DIMENSIONS:
        llm_col = col_map["q25_llm"].get(dim)
        tch_col = col_map["q26_teacher"].get(dim)
        if not llm_col or not tch_col:
            continue

        llm = pd.to_numeric(df[llm_col], errors="coerce")
        tch = pd.to_numeric(df[tch_col], errors="coerce")
        valid = pd.DataFrame({"llm": llm, "tch": tch}).dropna()
        diff = valid["llm"] - valid["tch"]
        nonzero_n = int((diff != 0).sum())

        if nonzero_n == 0:
            stat, p_val, r_rb = 0.0, 1.0, 0.0
        else:
            res = wilcoxon(valid["llm"], valid["tch"], zero_method="wilcox", alternative="two-sided")
            stat = float(res.statistic)
            p_val = float(res.pvalue)
            total_rank_sum = nonzero_n * (nonzero_n + 1) / 2.0
            r_rb = round(1.0 - (2.0 * stat) / total_rank_sum, 3)

        raw_results.append({
            "Dimension": dim,
            "Test": "Wilcoxon signed-rank",
            "Valid_N": int(len(valid)),
            "Nonzero_Pairs": nonzero_n,
            "Statistic_W": round(stat, 3),
            "p_value": round(p_val, 5),
            "Effect_Size_r": r_rb,
        })

    res_df = pd.DataFrame(raw_results)
    if not res_df.empty:
        # Holm-Bonferroni correction
        m = len(res_df)
        order = np.argsort(res_df["p_value"].values)
        holm_p = np.zeros(m)
        running_max = 0.0
        for rank, idx in enumerate(order):
            adj = min(1.0, res_df.loc[idx, "p_value"] * (m - rank))
            running_max = max(running_max, adj)
            holm_p[idx] = round(running_max, 5)
        res_df["p_holm"] = holm_p
        res_df["Significant_0.05_Holm"] = res_df["p_holm"] < 0.05

    return res_df


def compute_attitude_descriptives(df, col_map):
    """Compute descriptive statistics for Q7-Q15 attitudinal 1-7 Likert items."""
    rows = []
    for col in col_map["q7_to_q15_attitudes"]:
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        rows.append({
            "Question": col,
            "Valid_N": int(len(vals)),
            "Mean": round(float(vals.mean()), 3),
            "SD": round(float(vals.std(ddof=1)), 3),
            "Median": round(float(vals.median()), 2),
            "IQR": round(float(vals.quantile(0.75) - vals.quantile(0.25)), 2),
        })
    return pd.DataFrame(rows)


def compute_categorical_summary(df, col_map):
    """Compute frequencies and percentages for Q4, Q5, Q16, and Q17-Q22."""
    target_cols = []
    for key in ["q4_llm_freq", "q5_teacher_freq", "q16_overall_pref"]:
        if col_map[key]:
            target_cols.append(col_map[key])
    target_cols.extend(col_map["q17_to_q22_tasks"])

    rows = []
    for col in target_cols:
        counts = df[col].fillna("Missing").astype(str).value_counts()
        total = len(df)
        for cat, cnt in counts.items():
            rows.append({
                "Question": col,
                "Category": cat,
                "Count": int(cnt),
                "Percentage": round((cnt / total) * 100, 1),
            })
    return pd.DataFrame(rows)


def plot_dimension_means(comp_df, output_path):
    """Grouped bar chart comparing LLM vs Teacher mean ratings across 6 dimensions."""
    x = np.arange(len(comp_df))
    width = 0.36

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.bar(x - width / 2, comp_df["LLM_Mean"], width, label="ChatGPT / LLMs", color="#3498db")
    ax.bar(x + width / 2, comp_df["Teacher_Mean"], width, label="Teachers", color="#2ecc71")

    ax.set_ylabel("Mean Rating (1–7 Scale)")
    ax.set_title("Perceived Academic Explanation Quality: ChatGPT/LLMs vs. Teachers")
    ax.set_xticks(x)
    ax.set_xticklabels(comp_df["Dimension"], rotation=20, ha="right")
    ax.set_ylim(0, 7.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.show()


def plot_paired_differences(comp_df, output_path):
    """Horizontal bar chart of paired mean differences (LLM - Teacher)."""
    plot_df = comp_df.sort_values("Mean_Difference", ascending=True)
    colors = ["#2ecc71" if v < 0 else "#3498db" for v in plot_df["Mean_Difference"]]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(plot_df["Dimension"], plot_df["Mean_Difference"], color=colors)
    ax.axvline(0, color="black", linewidth=1, linestyle="--")
    ax.set_xlabel("Mean Paired Difference (LLM Rating − Teacher Rating)")
    ax.set_title("Paired Mean Differences Across Dimensions (>0 Favors LLM, <0 Favors Teacher)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.show()


def plot_overall_preference(df, col_map, output_path):
    """Bar chart of overall academic assistance preference (Q16)."""
    col = col_map["q16_overall_pref"]
    if not col:
        return
    counts = df[col].value_counts()

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.bar(counts.index.astype(str), counts.values, color="#9b59b6")
    ax.set_ylabel("Number of Students")
    ax.set_title("Overall Source Preference for Academic Help (Q16)")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.show()
