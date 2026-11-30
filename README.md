# Fake News Detection

Classifies news articles as real or fake. The project compares classic text processing with a BERT model from Hugging Face Transformers. It was a group coursework project for an NLP course (Group 11).

## Files

| File | What it is |
| --- | --- |
| `CW2_Group11_NLP.ipynb` | Final notebook: preprocessing, 70/15/15 train, validation and test split, BERT models, evaluation |
| `NLP_CW2.ipynb` | Earlier notebook that downloads the data from Kaggle and explores it |
| `CW2_Group11_NLP.pdf`, `CW2_Group11_NLP.pptx` | Report and presentation |
| `Fake.csv`, `True.csv` | Sample copies of the data (see the note below) |

## Dataset

[Fake News Detection on Kaggle](https://www.kaggle.com/datasets/jainpooja/fake-news-detection), two files: `Fake.csv` and `True.csv`.

The copies in this repository are cut off at 2 MiB, so the last row in each file is incomplete. Download the full files from Kaggle before you run the notebooks.

## Requirements

Python 3.8 or later, Jupyter, and: `pandas`, `numpy`, `matplotlib`, `seaborn`, `wordcloud`, `nltk`, `scikit-learn`, `torch`, `transformers`. A GPU makes the BERT training much faster. Google Colab works.

## Run it

1. Download the dataset and put `Fake.csv` and `True.csv` next to the notebook.
2. Open `CW2_Group11_NLP.ipynb` and run the cells in order.
