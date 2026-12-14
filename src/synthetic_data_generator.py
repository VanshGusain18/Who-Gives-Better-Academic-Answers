import os
import random
from datetime import datetime, timedelta
import pandas as pd


SURVEY_COLUMNS = [
    "Timestamp",
    "1. Do you agree to participate in this research survey?",
    "2. Are you 18 years of age or older?",
    "3. What is your program and current semester/year?",
    "4. How often do you use ChatGPT or other LLMs for academic study?",
    "5. How often do you ask teachers for academic help?",
    "6. How familiar are you with ChatGPT and other LLMs?",
    "7. ChatGPT/LLM answers are usually accurate for my academic subjects.",
    "8. Teachers understand my course requirements and academic context better.",
    "9. ChatGPT/LLMs provide academic answers faster than teachers.",
    "10. Teacher explanations help me understand the reasoning behind an answer, not just the final answer.",
    "11. ChatGPT/LLM explanations are clear and easy to understand.",
    "12. I trust teachers more when the academic task is important, such as an exam or major project.",
    "13. ChatGPT/LLMs make it easier for me to understand difficult academic concepts.",
    "14. Teachers provide useful guidance when I have follow-up questions or doubts.",
    "15. ChatGPT/LLMs can adapt explanations to my level and learning needs.",
    "16. Overall, which source do you prefer for academic help?",
    "17. Concept explanation — For example: What is Backpropagation?",
    "18. Step-by-step problem solving — For example: How do I approach a programming problem?",
    "19. Numerical or technical problem solving — For example: Calculate or interpret a technical metric.",
    "20. Course-specific questions — For example: Questions related to your syllabus, course, or institution.",
    "21. Writing improvement — For example: Improving clarity, structure, grammar, or tone.",
    "22. Follow-up questions and doubts — For example: Asking multiple questions to clarify a concept.",
    "23. What are the main reasons you prefer ChatGPT/LLMs for academic help?",
    "24. What are the main reasons you prefer teachers for academic help?",
    "25. Rate ChatGPT/LLMs on the following aspects. [Accuracy]",
    "25. Rate ChatGPT/LLMs on the following aspects. [Clarity of explanation]",
    "25. Rate ChatGPT/LLMs on the following aspects. [Helpfulness for understanding concepts]",
    "25. Rate ChatGPT/LLMs on the following aspects. [Practical usefulness]",
    "25. Rate ChatGPT/LLMs on the following aspects. [Ease of understanding]",
    "25. Rate ChatGPT/LLMs on the following aspects. [Trustworthiness]",
    "26. Rate teachers on the following aspects. [Accuracy]",
    "26. Rate teachers on the following aspects. [Clarity of explanation]",
    "26. Rate teachers on the following aspects. [Helpfulness for understanding concepts]",
    "26. Rate teachers on the following aspects. [Practical usefulness]",
    "26. Rate teachers on the following aspects. [Ease of understanding]",
    "26. Rate teachers on the following aspects. [Trustworthiness]",
    "27. Why do you prefer ChatGPT/LLMs or teachers for academic help?",
    "28. In what situations do you think ChatGPT/LLMs are more useful than teachers, and why?",
    "29. In what situations do you think teachers are more useful than ChatGPT/LLMs, and why?",
]


def generate_synthetic_survey(n_respondents=200, seed=42, output_path=None):
    """Generate a synthetic 40-column survey dataset for pipeline testing only."""
    rng = random.Random(seed)
    base_time = datetime(2025, 1, 15, 9, 0, 0)

    programs = [
        "B.Tech CSE, 7th Semester",
        "B.Tech CSE, 5th Semester",
        "B.Tech CSE with AI and DS, 7th Semester",
        "B.Tech IT, 6th Semester",
    ]
    freq_choices = ["Daily", "Several times a week", "Occasionally", "Rarely"]
    pref_choices = ["ChatGPT / LLMs", "Teachers", "Both equally"]
    task_choices = ["ChatGPT / LLMs", "Teachers", "Both equally"]

    llm_reasons = [
        "Available 24/7 with instant step-by-step explanations.",
        "Easy to ask multiple follow-up questions without hesitation.",
        "Helpful for quick debugging and summarizing concepts.",
    ]
    teacher_reasons = [
        "Teachers understand the exact syllabus and exam expectations.",
        "Better for deep conceptual doubts and personalized mentoring.",
        "More trustworthy for graded assignments and project guidance.",
    ]
    overall_reasons = [
        "I use ChatGPT for quick clarity and teachers for syllabus-specific doubts.",
        "LLMs are faster for basic concepts, while teachers are better for exams.",
        "Both complement each other depending on the complexity of the topic.",
    ]

    rows = []
    for i in range(n_respondents):
        ts = (base_time + timedelta(minutes=i * 17)).strftime("%d/%m/%Y %H:%M:%S")
        row = [
            ts,
            "I agree",
            "Yes",
            rng.choice(programs),
            rng.choice(freq_choices),
            rng.choice(freq_choices),
            rng.randint(3, 7),
            *[rng.randint(2, 7) for _ in range(9)],  # Q7-Q15
            rng.choice(pref_choices),
            *[rng.choice(task_choices) for _ in range(6)],  # Q17-Q22
            rng.choice(llm_reasons),
            rng.choice(teacher_reasons),
            *[rng.randint(3, 7) for _ in range(6)],  # Q25
            *[rng.randint(3, 7) for _ in range(6)],  # Q26
            rng.choice(overall_reasons),
            rng.choice(llm_reasons),
            rng.choice(teacher_reasons),
        ]
        rows.append(row)

    df = pd.DataFrame(rows, columns=SURVEY_COLUMNS)
    assert len(df.columns) == 40, f"Expected 40 columns, got {len(df.columns)}"

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False, encoding="utf-8-sig")

    return df
