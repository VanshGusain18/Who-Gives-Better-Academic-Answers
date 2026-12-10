import csv
import html
import re
import pandas as pd


EXPECTED_TOTAL_COLUMNS = 40


def read_survey_csv(input_path):
    """Read a Google Forms survey CSV, preserving quoted multiline fields."""
    df = pd.read_csv(
        input_path,
        encoding="utf-8-sig",
        quotechar='"',
        doublequote=True,
    )
    df.columns = df.columns.str.strip()
    return df


def clean_text(value):
    """Clean text while preserving punctuation, wording, and bullet content."""
    if pd.isna(value):
        return pd.NA

    text = html.unescape(str(value))
    text = re.sub(r"[\r\n]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text if text else pd.NA


def clean_likert(value):
    """Normalize 1-7 Likert/rating values (e.g. '7' or '7 = Excellent') to int."""
    if pd.isna(value):
        return pd.NA

    text = str(value).strip()
    if not text:
        return pd.NA

    match = re.match(r"^([1-7])(?:\s*=.*)?$", text)
    if match:
        return int(match.group(1))

    return pd.NA


def get_survey_columns(df):
    """Identify survey columns by header prefix rather than fragile positions."""
    cols = list(df.columns)

    def find_by_prefix(prefixes):
        return [
            col for col in cols
            if any(col.startswith(prefix) for prefix in prefixes)
        ]

    timestamp_cols = [col for col in cols if col.lower() == "timestamp"]
    consent_cols = find_by_prefix(["1."])
    age_cols = find_by_prefix(["2."])

    q6_cols = find_by_prefix(["6."])
    q7_to_q15_cols = find_by_prefix([f"{i}." for i in range(7, 16)])
    q25_cols = find_by_prefix(["25."])
    q26_cols = find_by_prefix(["26."])
    open_text_cols = find_by_prefix(["27.", "28.", "29."])

    return {
        "timestamp": timestamp_cols[0] if timestamp_cols else None,
        "consent": consent_cols[0] if consent_cols else None,
        "age": age_cols[0] if age_cols else None,
        "q6": q6_cols,
        "q7_to_q15": q7_to_q15_cols,
        "q25": q25_cols,
        "q26": q26_cols,
        "rating_cols": q6_cols + q7_to_q15_cols + q25_cols + q26_cols,
        "open_text": open_text_cols,
    }


def validate_survey_structure(df):
    """Validate that the DataFrame matches the expected 40-column survey schema."""
    col_map = get_survey_columns(df)
    issues = []

    if len(df.columns) != EXPECTED_TOTAL_COLUMNS:
        issues.append(
            f"Expected {EXPECTED_TOTAL_COLUMNS} columns, found {len(df.columns)}."
        )
    if not col_map["timestamp"]:
        issues.append("Missing 'Timestamp' column.")
    if not col_map["consent"]:
        issues.append("Missing Q1 consent column.")
    if not col_map["age"]:
        issues.append("Missing Q2 age eligibility column.")
    if len(col_map["q7_to_q15"]) != 9:
        issues.append(f"Expected 9 Q7-Q15 columns, found {len(col_map['q7_to_q15'])}.")
    if len(col_map["q25"]) != 6:
        issues.append(f"Expected 6 Q25 columns, found {len(col_map['q25'])}.")
    if len(col_map["q26"]) != 6:
        issues.append(f"Expected 6 Q26 columns, found {len(col_map['q26'])}.")
    if len(col_map["open_text"]) != 3:
        issues.append(
            f"Expected 3 open-text columns (Q27-Q29), found {len(col_map['open_text'])}."
        )

    return {"valid": len(issues) == 0, "issues": issues, "columns": col_map}


def _normalize_yes_no(value, yes_values, no_values):
    if pd.isna(value):
        return pd.NA
    normalized = str(value).strip().lower()
    if normalized in yes_values:
        return "Yes"
    if normalized in no_values:
        return "No"
    return value


def preprocess_data(input_path, output_path):
    """Read, clean, normalize, and export survey responses."""
    df = read_survey_csv(input_path)
    structure = validate_survey_structure(df)
    col_map = structure["columns"]

    if not structure["valid"]:
        print("WARNING: Survey structure validation issues:")
        for issue in structure["issues"]:
            print(" -", issue)

    # Clean all text/object columns
    for column in df.select_dtypes(include=["object", "string"]).columns:
        df[column] = df[column].apply(clean_text)

    # Normalize consent and age eligibility without dropping ineligible rows
    if col_map["consent"]:
        df[col_map["consent"]] = df[col_map["consent"]].apply(
            lambda x: _normalize_yes_no(
                x,
                yes_values={"i agree", "agree", "yes"},
                no_values={"i do not agree", "do not agree", "no"},
            )
        )

    if col_map["age"]:
        df[col_map["age"]] = df[col_map["age"]].apply(
            lambda x: _normalize_yes_no(
                x,
                yes_values={"yes", "i am 18 years of age or older"},
                no_values={"no", "i am under 18 years of age"},
            )
        )

    # Normalize Likert & rating columns (Q6, Q7-Q15, Q25, Q26)
    unparsed_ratings = {}
    for column in col_map["rating_cols"]:
        raw_series = df[column]
        cleaned_series = raw_series.apply(clean_likert)
        bad_mask = raw_series.notna() & cleaned_series.isna()
        if bad_mask.any():
            unparsed_ratings[column] = raw_series[bad_mask].tolist()
        df[column] = cleaned_series.astype("Int64")

    if unparsed_ratings:
        print("WARNING: Unparsed rating values detected:")
        for col, vals in unparsed_ratings.items():
            print(f" - {col}: {vals}")

    # Convert timestamp
    if col_map["timestamp"]:
        df[col_map["timestamp"]] = pd.to_datetime(
            df[col_map["timestamp"]], errors="coerce", dayfirst=True
        )

    df.to_csv(output_path, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_ALL)

    print("Data preprocessing completed successfully!")
    print("-" * 40)
    print("Rows:", len(df))
    print("Columns:", len(df.columns))
    print("Missing values:", int(df.isna().sum().sum()))
    print("Duplicate rows:", int(df.duplicated().sum()))
    print("Output:", output_path)

    return df
