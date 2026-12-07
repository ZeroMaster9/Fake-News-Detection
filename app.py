"""Fake news detection demo.

A small Streamlit front end for the model in model/fake_news_lr.joblib:
TF-IDF (word 1-2 grams) plus logistic regression, trained on the ISOT Fake
News dataset. See train_model.py for how the model was built and evaluated.
"""

from pathlib import Path

import joblib
import numpy as np
import streamlit as st

MODEL_PATH = Path(__file__).parent / "model" / "fake_news_lr.joblib"

EXAMPLES = {
    "Wire report (Reuters style)": (
        "WASHINGTON (Reuters) - The U.S. Senate on Tuesday approved a spending "
        "bill that keeps the government funded through January, sending it to "
        "the White House for the president's signature. The measure passed 67-31 "
        "after Republican and Democratic leaders agreed to drop two provisions on "
        "health spending. Senator Mark Meadows said the compromise was needed to "
        "avoid a shutdown."
    ),
    "Clickbait political post": (
        "BREAKING: You will NOT believe what Obama just said about the deep state! "
        "The mainstream media is completely SILENT about this shocking truth. Share "
        "this before it gets deleted! The liberal elites are terrified that this "
        "video is going viral."
    ),
    "Local news, not from the dataset": (
        "The city council voted 7-2 on Monday to approve a budget that raises "
        "library funding by 4 percent next year. Council member Dana Whitfield "
        "said the money will pay for longer weekend hours at the two branch "
        "libraries. The budget takes effect in July."
    ),
}

# Function words carry real weight in the model but read as noise in the UI.
DISPLAY_STOPWORDS = set("""a an and are as at be been but by can could for from had has have
he her his i if in into is it its just more most no not of on or our out over she
so some than that the their them then there these they this those to up was we were
what when where which who will with would you your""".split())

VERDICT_BANDS = [
    (0.20, "Leans real"),
    (0.40, "Slightly leans real"),
    (0.60, "Too close to call"),
    (0.80, "Slightly leans fake"),
    (1.01, "Leans fake"),
]


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def top_terms(pipe, text, k=8):
    """Words in `text` that pushed the score the most, either way."""
    vectorizer = pipe.named_steps["tfidfvectorizer"]
    classifier = pipe.named_steps["logisticregression"]
    row = vectorizer.transform([text])
    if row.nnz == 0:
        return [], []
    names = vectorizer.get_feature_names_out()
    contributions = row.data * classifier.coef_[0][row.indices]
    order = np.argsort(contributions)
    toward_fake = [
        (names[row.indices[i]], float(contributions[i]))
        for i in order[::-1]
        if contributions[i] > 0 and names[row.indices[i]] not in DISPLAY_STOPWORDS
    ][:k]
    toward_real = [
        (names[row.indices[i]], float(-contributions[i]))
        for i in order
        if contributions[i] < 0 and names[row.indices[i]] not in DISPLAY_STOPWORDS
    ][:k]
    return toward_fake, toward_real


def verdict(probability_fake):
    for edge, label in VERDICT_BANDS:
        if probability_fake < edge:
            return label
    return VERDICT_BANDS[-1][1]


def main():
    st.set_page_config(page_title="Fake news detection", page_icon="📰", layout="centered")

    st.title("Fake news detection")
    st.write(
        "Paste a news article and a classifier trained on the "
        "[ISOT Fake News dataset](https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/) "
        "will score it. It reads the writing, not the facts: treat the score as a hint, not a verdict."
    )

    pipe = load_model()

    example = st.selectbox("Try an example", ["None"] + list(EXAMPLES))
    default_text = EXAMPLES.get(example, "")

    article = st.text_area(
        "Article text",
        value=default_text,
        height=220,
        placeholder="Paste a headline and the article body here.",
    )

    if st.button("Check this article", type="primary"):
        cleaned = article.strip()
        if len(cleaned) < 40:
            st.warning("Paste at least a couple of sentences. Short text is unreliable.")
        else:
            probability_fake = float(pipe.predict_proba([cleaned])[0][1])
            st.subheader(verdict(probability_fake))
            st.progress(probability_fake)
            st.caption(
                f"Model score: {probability_fake:.0%} toward fake, "
                f"{1 - probability_fake:.0%} toward real."
            )

            toward_fake, toward_real = top_terms(pipe, cleaned)
            left, right = st.columns(2)
            with left:
                st.markdown("**Pushed toward fake**")
                if toward_fake:
                    for term, weight in toward_fake:
                        st.write(f"`{term}`  {weight:+.2f}")
                else:
                    st.write("Nothing in this text.")
            with right:
                st.markdown("**Pushed toward real**")
                if toward_real:
                    for term, weight in toward_real:
                        st.write(f"`{term}`  {weight:+.2f}")
                else:
                    st.write("Nothing in this text.")

            st.caption(
                "These are the words the model weighed most heavily. They show what the "
                "model reacts to, which is mostly style and vocabulary."
            )

    with st.expander("What this model is, and what it is not"):
        st.markdown(
            """
**What it is.** TF-IDF over word unigrams and bigrams (up to 300,000 features)
fed to a logistic regression classifier. Trained on 34,103 articles from the
ISOT dataset (about 17,000 flagged fake, about 17,000 Reuters wire copy). On a
held-out test split of 5,116 articles it scores 98.9% accuracy. The split is the
same 70/15/15 split the coursework notebook uses, with the same seed.

**What it is not.** It is not the BERT model from the coursework report. That
model is fine-tuned on article titles and reaches 92% on its test split, but its
saved weights are about 440 MB, which does not fit in a GitHub repository or a
free Streamlit instance, so the live demo uses the lighter model. It is also not
a fact checker: it never looks anything up, and it cannot tell you whether a
claim is true.

**Why the score can mislead.** The dataset is not balanced in subject matter.
"Real" means Reuters wire copy and "fake" means articles from outlets flagged by
fact checkers, so the model mostly learns writing style: datelines, "said",
attribution and neutral wording pull toward real, while capitals, exclamation
marks and share-this phrasing pull toward fake. A true article written in a
tabloid voice will lean fake, and a fabricated article written like a wire
report can lean real. The articles are US politics from 2016-2017, so anything
from another country, topic or era is outside what the model saw.

**Where it is weakest.** Short texts, headlines on their own, sarcasm, opinion
columns, and anything that is not English news.
            """
        )

    st.divider()
    st.caption(
        "Built from the coursework project in this repository. "
        "Source and training script: train_model.py."
    )


if __name__ == "__main__":
    main()
