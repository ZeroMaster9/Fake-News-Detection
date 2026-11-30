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

Python 3.8 or later, Jupyter, and: `pandas`, `numpy`, `matplotlib`, `seaborn`, `wordcloud`, `nltk`, `scikit-learn`, `torch`, `transformers`, `tensorboard`. The notebook uses a GPU when there is one and the CPU otherwise. The BERT training is slow on a CPU. Google Colab works.

## Run it

1. Download the dataset and put the full `Fake.csv` and `True.csv` next to the notebook.
2. Open `CW2_Group11_NLP.ipynb` and run the cells in order.

## Tested

What was run, on a 1-CPU machine with about 1 GB of RAM and no GPU, with Python 3.10, torch 2.14 and a current transformers release:

- The copies of `Fake.csv` and `True.csv` in this repository cannot be read by `pandas.read_csv` as they are (error: EOF inside string), because they are cut off mid-row. With the incomplete last row dropped, 808 fake and 828 true articles are readable.
- With only those 1,636 articles, cells 0 to 45 of `CW2_Group11_NLP.ipynb` ran without errors: preprocessing, split, BERT tokenizing, one training epoch (instead of the notebook's 4) and the test report. That report showed 0.68 accuracy on 246 test articles. This is a smoke test of the code on a small sample, not the project's result. The accuracy of the full 4-epoch run on the full dataset was not reproduced.
- The second model (cells 46 onward) and `NLP_CW2.ipynb` were not run. `NLP_CW2.ipynb` downloads the data from Kaggle with your own `kaggle.json` and is written for Colab (`/content` paths, `google.colab`), so it was not changed.

## Fixed

The notebook failed on current library versions. `tokenizer.batch_encode_plus(..., pad_to_max_length=True)` and `from transformers import AdamW` no longer exist, and the device was fixed to CUDA. The notebook now calls the tokenizer directly with `padding='max_length'`, uses `torch.optim.AdamW`, and falls back to the CPU.
