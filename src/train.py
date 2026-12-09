import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "articles.csv"
MODEL_PATH = ROOT / "models" / "baseline.joblib"
METADATA_PATH = ROOT / "models" / "metadata.json"
REPORT_PATH = ROOT / "reports" / "metrics.md"

MIN_EXAMPLES = 500
EXPECTED = {"accuracy": 0.806, "macro_f1": 0.615, "weighted_f1": 0.813}
TOLERANCE = 0.002


def load_data() -> pd.DataFrame:
    df = pd.read_csv(
        DATA_PATH,
        usecols=["title", "text", "date", "category"],
        parse_dates=["date"],
    )
    df["title"] = df["title"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)
    df["input"] = (df["title"].str.strip() + " " + df["text"].str.strip()).str.strip()
    df = df.drop_duplicates("title")
    return df


def split_by_date(df: pd.DataFrame):
    cut = df["date"].quantile(0.8)
    train = df[df["date"] <= cut].copy()
    test = df[df["date"] > cut].copy()
    return train, test, cut


def group_rare_categories(train: pd.DataFrame, test: pd.DataFrame):
    counts = train["category"].value_counts()
    keep = set(counts[counts >= MIN_EXAMPLES].index)

    def group(series: pd.Series) -> pd.Series:
        return series.where(series.isin(keep), "outros")

    train = train.assign(category=group(train["category"]))
    test = test.assign(category=group(test["category"]))
    return train, test, sorted(keep)


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                    max_features=200000,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=1.0,
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )


def evaluate(y_true, y_pred) -> dict:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted")), 4),
    }


def check_metrics(metrics: dict) -> list[str]:
    mismatches = []
    for key, expected in EXPECTED.items():
        actual = metrics[key]
        if abs(actual - expected) > TOLERANCE:
            mismatches.append(f"{key}: esperado {expected:.3f}, obtido {actual:.3f}")
    return mismatches


def write_report(metrics: dict, report: str, cut, n_train: int, n_test: int, n_classes: int) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(
        [
            "# Métricas (teste temporal)",
            "",
            f"- Corte temporal (quantil 0.8): {cut.date()}",
            f"- Treino: {n_train} | Teste: {n_test}",
            f"- Classes (após agrupar raras em `outros`): {n_classes}",
            "",
            "## Resultado",
            "",
            f"- Acurácia: {metrics['accuracy']:.3f}",
            f"- F1 macro: {metrics['macro_f1']:.3f}",
            f"- F1 ponderado: {metrics['weighted_f1']:.3f}",
            "",
            "## Classification report",
            "",
            "```text",
            report.rstrip(),
            "```",
            "",
        ]
    )
    REPORT_PATH.write_text(content, encoding="utf-8")


def write_metadata(metrics: dict, cut, classes: list[str], kept_categories: list[str]) -> None:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "version": "baseline-title-text-logreg-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "data": {
            "path": DATA_PATH.name,
            "input": "title + ' ' + text (strip, fillna empty)",
            "dedup": "drop_duplicates(title)",
            "split": {
                "type": "temporal",
                "quantile": 0.8,
                "cutoff_date": str(cut.date()),
            },
            "min_examples_per_category": MIN_EXAMPLES,
            "rare_categories_grouped_as": "outros",
        },
        "model": {
            "pipeline": [
                {
                    "name": "tfidf",
                    "class": "TfidfVectorizer",
                    "params": {
                        "ngram_range": [1, 2],
                        "min_df": 2,
                        "sublinear_tf": True,
                        "max_features": 200000,
                    },
                },
                {
                    "name": "clf",
                    "class": "LogisticRegression",
                    "params": {
                        "C": 1.0,
                        "class_weight": "balanced",
                        "max_iter": 1000,
                        "random_state": 42,
                    },
                },
            ]
        },
        "classes": classes,
        "kept_categories_before_outros": kept_categories,
        "metrics": metrics,
        "uncertainty_threshold": 0.45,
        "threshold_note": "Provisório (MVP); não calibrado em conjunto de validação.",
    }
    METADATA_PATH.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    df = load_data()
    train, test, cut = split_by_date(df)
    train2, test2, kept = group_rare_categories(train, test)

    pipe = build_pipeline()
    pipe.fit(train2["input"], train2["category"])
    pred = pipe.predict(test2["input"])

    metrics = evaluate(test2["category"], pred)
    report = classification_report(test2["category"], pred, digits=4, zero_division=0)

    write_report(metrics, report, cut, len(train2), len(test2), len(pipe.classes_))
    joblib.dump(pipe, MODEL_PATH)
    write_metadata(metrics, cut, [str(c) for c in pipe.classes_], kept)

    print(f"cut={cut.date()} train={len(train2)} test={len(test2)} classes={len(pipe.classes_)}")
    print(f"accuracy={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f} weighted_f1={metrics['weighted_f1']:.4f}")
    print(f"model -> {MODEL_PATH}")
    print(f"metadata -> {METADATA_PATH}")
    print(f"report -> {REPORT_PATH}")

    mismatches = check_metrics(metrics)
    if mismatches:
        print("MISMATCH:")
        for m in mismatches:
            print(f"- {m}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
