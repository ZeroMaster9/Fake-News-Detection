"""Train and evaluate the model behind the live demo.

Reads the full Fake.csv and True.csv from the ISOT dataset (download them from
Kaggle: https://www.kaggle.com/datasets/jainpooja/fake-news-detection), trains
TF-IDF + logistic regression, prints the held-out score, and writes
model/fake_news_lr.joblib.

    python train_model.py

The split is the same one the coursework notebook uses: 70/15/15 with
random_state=2018, stratified on the label.
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

HERE = Path(__file__).parent
MODEL_PATH = HERE / "model" / "fake_news_lr.joblib"


def load_dataset(fake_path="Fake.csv", true_path="True.csv"):
    fake = pd.read_csv(fake_path)
    true = pd.read_csv(true_path)
    fake["label"] = 1
    true["label"] = 0
    df = pd.concat([fake[["text", "label"]], true[["text", "label"]]], ignore_index=True)
    df = df.dropna(subset=["text"]).drop_duplicates(subset=["text"])
    df["text"] = df["text"].astype(str).str.strip()
    return df[df["text"].str.len() > 20]


def build_model():
    return make_pipeline(
        TfidfVectorizer(
            sublinear_tf=True,
            ngram_range=(1, 2),
            min_df=2,
            max_features=300_000,
            strip_accents="unicode",
        ),
        LogisticRegression(max_iter=2000, C=4.0),
    )


def main():
    df = load_dataset()
    print(f"{len(df):,} articles, {df.label.mean():.1%} fake")

    train_text, temp_text, train_labels, temp_labels = train_test_split(
        df["text"], df["label"], random_state=2018, test_size=0.3, stratify=df["label"]
    )
    val_text, test_text, val_labels, test_labels = train_test_split(
        temp_text, temp_labels, random_state=2018, test_size=0.5, stratify=temp_labels
    )
    print(f"train {len(train_text):,} / val {len(val_text):,} / test {len(test_text):,}")

    model = build_model()
    model.fit(train_text, train_labels)
    print(f"validation accuracy {accuracy_score(val_labels, model.predict(val_text)):.4f}")

    # The shipped model is refit on train + validation.
    model = build_model()
    model.fit(
        pd.concat([train_text, val_text]),
        pd.concat([train_labels, val_labels]),
    )
    predictions = model.predict(test_text)
    print(f"test accuracy {accuracy_score(test_labels, predictions):.4f}")
    print(classification_report(test_labels, predictions, target_names=["real", "fake"]))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH, compress=3)
    print(f"wrote {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
