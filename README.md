# Fake News Detection with Classical Machine Learning

A text-classification pipeline that tries to separate real from fake news articles using TF-IDF features and classical models. Built in Python in Google Colab.

**Main finding:** every method performed at chance level. Inspection suggests this is because the dataset's article text is random word sequences with no link to the labels, so it cannot be used to judge detection methods. See [What I found](#what-i-found).

## Dataset

[Fake News Detection dataset](https://www.kaggle.com/datasets/mahdimashayekhi/fake-news-detection-dataset) from Kaggle.

- 20,000 articles: 10,056 labelled fake and 9,944 labelled real.
- Columns: title, text, date, source, author, category, label.
- `source` and `author` each have 1,000 missing values; the pipeline uses only `text` and `label`.

## Method

1. **Preprocessing:** lowercase, remove HTML tags and non-letter characters, tokenise, remove stop words and very short tokens, lemmatise.
2. **Rule-based classifier:** predicts "fake" when a list of sensational keywords (for example "shocking", "secret", "conspiracy") outweighs a list of reporting terms (for example "reported", "confirmed", "evidence").
3. **Features:** TF-IDF with up to 5,000 unigram and bigram features.
4. **Models:** Multinomial Naive Bayes and Logistic Regression.
5. **Evaluation:** stratified 80/20 train/test split (4,000 test articles, `random_state=42`) with accuracy, precision, recall, F1 and ROC-AUC. The rule-based classifier needs no training, so it was scored on all 20,000 articles.

## Results

| Model | Accuracy | F1 (weighted) |
|---|---|---|
| Logistic Regression (TF-IDF) | 0.510 | 0.510 |
| Naive Bayes (TF-IDF) | 0.506 | 0.501 |
| Rule-based classifier | 0.500 | n/a (see note) |

Logistic Regression ROC-AUC: **0.507**, which is essentially random guessing.

The rule-based classifier mostly predicts "real" (recall 0.92 for real, 0.09 for fake), so its accuracy is close to 50% by default.

## What I found

The near-chance results are unlikely to be a weakness of the models. Looking at the data:

- Article titles and text are random strings of words with no coherent sentences (for example, "Foreign Democrat final.").
- Real and fake articles have almost identical length distributions (mean about 1,634 and 1,637 characters).

This suggests the dataset is synthetic and that its labels carry no signal in the text. A frequency-based model cannot learn a pattern that is not there, so these results should not be read as evidence about how hard real fake news is to detect.

## Limitations

- The results come from a dataset that appears unsuitable for evaluating detection methods.
- Only classical models and TF-IDF features were tried.
- The keyword lists in the rule-based classifier were chosen by hand and not tuned.

## Next steps

- Re-run the same pipeline on a real labelled dataset of news articles (for example LIAR or ISOT) to get meaningful results.
- Compare with sentence embeddings or a fine-tuned transformer model.
- Check whether the source or category columns leak the label.

## Running the notebook

1. Download the dataset from the Kaggle link above.
2. Open the notebook in Google Colab and upload the CSV file when prompted.
3. Run all cells. Libraries used: pandas, numpy, scikit-learn, NLTK, matplotlib, seaborn and wordcloud.

## Author

Chinwe Lilian Ajanwachukwu — MSc Artificial Intelligence Technology, University of Northumbria at Newcastle.
Contact: chinweajanwachukwu@gmail.com | GitHub: [Chinweajanwachukwu5](https://github.com/Chinweajanwachukwu5)
