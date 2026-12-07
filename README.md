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

Python 3.8 or later, Jupyter, and: `pandas`, `numpy`, `matplotlib`, `seaborn`, `wordcloud`, `nltk`, `scikit-learn`, `torch`, `transformers`, `tensorboard`. The notebook uses a GPU when there is one and the CPU otherwise. Training BERT is slow on a CPU. Google Colab works.

## Run it

1. Download the dataset and put the full `Fake.csv` and `True.csv` next to the notebook.
2. Open `CW2_Group11_NLP.ipynb` and run the cells in order.

## Notes

- `pandas.read_csv` fails on the `Fake.csv` and `True.csv` in this repository ("EOF inside string"), because both are cut off mid-row. Use the full files from Kaggle. Dropping the incomplete last row leaves 808 fake and 828 true articles.
- Trained on that subset for one epoch (the notebook uses 4), `CW2_Group11_NLP.ipynb` reaches 0.68 accuracy on 246 test articles. The full dataset is needed for the full results.
- `NLP_CW2.ipynb` is the Colab version. It uses `/content` paths and `google.colab`, and downloads the data from Kaggle with your own `kaggle.json`.

## What changed

`tokenizer.batch_encode_plus(..., pad_to_max_length=True)` and `from transformers import AdamW` no longer exist in current transformers, and the device was fixed to CUDA. `CW2_Group11_NLP.ipynb` now calls the tokenizer directly with `padding='max_length'`, uses `torch.optim.AdamW`, and falls back to the CPU when there is no GPU.

## License

MIT. See `LICENSE`.
