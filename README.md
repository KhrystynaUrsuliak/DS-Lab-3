# DS Lab 3 — Free Text and NLP in Data Science

Implementation of the seven [university laboratory tasks](https://github.com/UNI-DS/DS-Lab-3).

## Setup

Use Python 3.11 or 3.12. From the repository root, in PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m nltk.downloader wordnet omw-1.4 punkt
```

On Linux/macOS, activate the environment with `source venv/bin/activate`.

## Tasks

| Task | Module | Implementation |
|---|---|---|
| 1 | task1_text_cleaning.py | Lowercase, punctuation removal, tokenization |
| 2 | task2_stemm_lemma.py | Porter stemming and WordNet lemmatization |
| 3 | task3_BoW.py | CountVectorizer and word frequencies |
| 4 | task4_TFIDF.py | TfidfVectorizer and term weighting |
| 5 | task5_word2vec.py | Word embeddings and cosine word similarity |
| 6 | task6_Ngrams.py | N-gram generation and counting |
| 7 | task7_nlp_pipeline.py | Integrated analysis, corpus statistics, document similarity, keywords and vectorization comparison |

## Run the dashboard

```powershell
python -m streamlit run app.py
```

Choose any of the seven tasks, enter example or custom text, and inspect the results.

## Run individual tasks

```powershell
python -m src.task1_text_cleaning
python -m src.task2_stemm_lemma
python -m src.task3_BoW
python -m src.task4_TFIDF
python -m src.task5_word2vec
python -m src.task6_Ngrams
python -m src.task7_nlp_pipeline
```

## Tests

```powershell
python -m pytest tests/ -v
```

Original university unit tests are preserved. GitHub Actions runs the test suite on pushes and pull requests.

## Implementation notes

WordNet lemmatization uses the default noun part of speech, as required by the examples. Tokenization uses NLTK's preserve_line option, which avoids needing a sentence tokenizer for these tasks. BoW and TF-IDF include one-character words and numbers. The integrated pipeline counts n-grams within individual documents to avoid artificial cross-document phrases, retains stop words, and returns zero similarity for zero-vector documents. Word2Vec embeddings trained on small example corpora demonstrate the algorithm but are not reliable general-purpose semantic models.
