# Fake News Detection

Classifies news articles as real or fake. The project compares classic text processing with a BERT model from Hugging Face Transformers. It was a group coursework project for an NLP course (Group 11).

**Live demo:** [fake-news-detection.streamlit.app](https://fake-news-detection-najplrxhmvfmttbvcpunzo.streamlit.app/). Paste an article and get a real or fake score.

## Files

| File | What it is |
| --- | --- |
| `app.py` | Streamlit app behind the live demo: paste an article, get a score |
| `train_model.py` | Trains the demo model and writes `model/fake_news_lr.joblib` |
| `model/fake_news_lr.joblib` | The trained demo model (TF-IDF + logistic regression, 6 MB) |
| `requirements.txt` | What the demo app needs |
| `CW2_Group11_NLP.ipynb` | Final notebook: preprocessing, 70/15/15 train, validation and test split, BERT models, evaluation |
| `NLP_CW2.ipynb` | Earlier notebook that downloads the data from Kaggle and explores it |
| `CW2_Group11_NLP.pdf`, `CW2_Group11_NLP.pptx` | Report and presentation |
| `Fake.csv`, `True.csv` | Sample copies of the data (see the note below) |

## The demo

It is live at [fake-news-detection.streamlit.app](https://fake-news-detection-najplrxhmvfmttbvcpunzo.streamlit.app/).

Run it with `streamlit run app.py` (see below). It is a lighter model than the one in the notebooks: TF-IDF over word unigrams
and bigrams, then logistic regression, trained on 34,103 articles from the full ISOT
dataset. It scores 98.9% accuracy on a held-out 5,116-article test split, using the
same 70/15/15 split and seed as the notebook. Training takes about 20 seconds on a CPU.

The BERT model from the report is not deployed. Its saved weights are about 440 MB,
over GitHub's 100 MB file limit and more than a free Streamlit instance handles well.

The demo is deliberately blunt about its own limits, and so is this section. The
dataset's "real" class is Reuters wire copy and its "fake" class is articles from
outlets flagged by fact checkers, so the model mostly learns writing style rather than
truth. A true article written in a tabloid voice can score fake, and a fabrication
written like a wire report can score real. It only ever saw US politics from 2016-2017.

## Dataset

[Fake News Detection on Kaggle](https://www.kaggle.com/datasets/jainpooja/fake-news-detection), two files: `Fake.csv` and `True.csv`.

The copies in this repository are cut off at 2 MiB, so the last row in each file is incomplete. Download the full files from Kaggle before you run the notebooks or `train_model.py`.

## Requirements

Python 3.8 or later, Jupyter, and: `pandas`, `numpy`, `matplotlib`, `seaborn`, `wordcloud`, `nltk`, `scikit-learn`, `torch`, `transformers`, `tensorboard`. The notebook uses a GPU when there is one and the CPU otherwise. Training BERT is slow on a CPU. Google Colab works.

## Run it

1. Download the dataset and put the full `Fake.csv` and `True.csv` next to the notebook.
2. Open `CW2_Group11_NLP.ipynb` and run the cells in order.

To run the demo app locally:

```
pip install -r requirements.txt
streamlit run app.py
```

To rebuild the model, put the full `Fake.csv` and `True.csv` next to `train_model.py` and run `python train_model.py`.

## Notes

- `pandas.read_csv` fails on the `Fake.csv` and `True.csv` in this repository ("EOF inside string"), because both are cut off mid-row. Use the full files from Kaggle. Dropping the incomplete last row leaves 808 fake and 828 true articles.
- Trained on that subset for one epoch (the notebook uses 4), `CW2_Group11_NLP.ipynb` reaches 0.68 accuracy on 246 test articles. The full dataset is needed for the full results.
- `NLP_CW2.ipynb` is the Colab version. It uses `/content` paths and `google.colab`, and downloads the data from Kaggle with your own `kaggle.json`.

## What changed

`tokenizer.batch_encode_plus(..., pad_to_max_length=True)` and `from transformers import AdamW` no longer exist in current transformers, and the device was fixed to CUDA. `CW2_Group11_NLP.ipynb` now calls the tokenizer directly with `padding='max_length'`, uses `torch.optim.AdamW`, and falls back to the CPU when there is no GPU.

## License

MIT. See `LICENSE`.
