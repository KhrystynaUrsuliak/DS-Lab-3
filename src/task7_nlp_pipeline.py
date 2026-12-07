"""Task 7: Integrated NLP Pipeline."""
from typing import List, Dict, Any, Tuple
from collections import Counter
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from src.task1_text_cleaning import clean_and_tokenize
from src.task2_stemm_lemma import stem_and_lemmatize
from src.task5_word2vec import train_word2vec
from src.task6_Ngrams import generate_ngrams


def _validate_documents(documents: List[str]) -> None:
    if not isinstance(documents, list):
        raise TypeError("Documents must be a list")
    if not documents:
        raise ValueError("Documents cannot be empty")
    if any(not isinstance(doc, str) for doc in documents):
        raise TypeError("All documents must be strings")
    if len(documents) < 2:
        raise ValueError("At least 2 documents are required")


def analyze_documents(
    documents: List[str],
    use_lemmatization: bool = True,
    ngram_range: Tuple[int, int] = (1, 2),
    vector_method: str = "tfidf"
) -> Dict[str, Any]:
    """Preprocess, vectorize, embed and compare a corpus of documents."""
    _validate_documents(documents)
    if vector_method not in ("bow", "tfidf"):
        raise ValueError("vector_method must be 'bow' or 'tfidf'")
    if (not isinstance(ngram_range, tuple) or len(ngram_range) != 2
            or any(type(n) is not int or n < 1 for n in ngram_range)
            or ngram_range[0] > ngram_range[1]):
        raise ValueError("Invalid ngram_range")
    preprocessed_docs = []
    for doc in documents:
        tokens = clean_and_tokenize(doc) if doc.strip() else []
        if tokens:
            variants = stem_and_lemmatize(tokens)
            tokens = variants["lemmatized" if use_lemmatization else "stemmed"]
        preprocessed_docs.append(tokens)

    all_tokens = [word for tokens in preprocessed_docs for word in tokens]
    total_tokens = len(all_tokens)
    unique_tokens = len(set(all_tokens))
    avg_doc_length = total_tokens / len(documents)
    processed_texts = [" ".join(tokens) for tokens in preprocessed_docs]
    labels = [f"doc_{i}" for i in range(len(documents))]
    vectorizer_class = CountVectorizer if vector_method == "bow" else TfidfVectorizer
    vectorizer = vectorizer_class(ngram_range=ngram_range, token_pattern=r"(?u)\b\w+\b")
    if any(len(tokens) >= ngram_range[0] for tokens in preprocessed_docs):
        matrix = vectorizer.fit_transform(processed_texts)
        feature_names = vectorizer.get_feature_names_out().tolist()
        feature_df = pd.DataFrame(matrix.toarray(), index=labels, columns=feature_names)
        similarity = cosine_similarity(matrix)
        similarity = np.clip(similarity, 0.0, 1.0)
    else:
        feature_names = []
        feature_df = pd.DataFrame(index=labels)
        similarity = np.zeros((len(documents), len(documents)))

    # A zero-vector document has no defined cosine direction.
    # Leave its similarity scores at zero rather than inventing matches.
    similarity_df = pd.DataFrame(similarity, index=labels, columns=labels)

    sentences = [tokens for tokens in preprocessed_docs if tokens]
    word2vec_model = train_word2vec(sentences, workers=1) if sentences else None
    vocabulary_size = len(word2vec_model.wv) if word2vec_model is not None else 0
    vector_size = word2vec_model.wv.vector_size if word2vec_model is not None else 0

    # Count within each document; do not create artificial cross-document phrases.
    bigrams = Counter(gram for text in processed_texts if text for gram in generate_ngrams(text, 2))
    trigrams = Counter(gram for text in processed_texts if text for gram in generate_ngrams(text, 3))
    total_bigrams = sum(bigrams.values())
    bigram_diversity = len(bigrams) / total_bigrams if total_bigrams else 0.0

    return {
        "preprocessed": {
            "documents": preprocessed_docs,
            "total_tokens": total_tokens,
            "unique_tokens": unique_tokens,
            "avg_doc_length": round(avg_doc_length, 2)
        },
        "vectorization": {
            "method": vector_method,
            "feature_matrix": feature_df,
            "feature_names": feature_names,
            "shape": feature_df.shape
        },
        "word_embeddings": {
            "model": word2vec_model,
            "vocabulary_size": vocabulary_size,
            "vector_size": vector_size
        },
        "ngram_analysis": {
            "top_bigrams": bigrams.most_common(10),
            "top_trigrams": trigrams.most_common(10),
            "bigram_diversity": round(bigram_diversity, 3)
        },
        "document_similarity": similarity_df
    }


def _validate_row(doc_index, matrix, top_n, name):
    if not isinstance(matrix, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame")
    if type(doc_index) is not int or not 0 <= doc_index < len(matrix):
        raise ValueError(f"doc_index must be between 0 and {len(matrix) - 1}")
    if type(top_n) is not int or top_n < 1:
        raise ValueError("top_n must be a positive integer")


def find_similar_documents(doc_index: int, similarity_matrix: pd.DataFrame,
                           top_n: int = 3) -> List[Tuple[int, float]]:
    """Rank the other documents by descending cosine similarity."""
    _validate_row(doc_index, similarity_matrix, top_n, "similarity_matrix")
    if similarity_matrix.shape[0] != similarity_matrix.shape[1]:
        raise ValueError("similarity_matrix must be square")
    scores = [(i, float(score)) for i, score in enumerate(similarity_matrix.iloc[doc_index])
              if i != doc_index]
    scores.sort(key=lambda item: (-item[1], item[0]))
    return [(i, round(score, 4)) for i, score in scores[:top_n]]


def get_document_keywords(doc_index: int, feature_matrix: pd.DataFrame,
                          top_n: int = 5) -> List[Tuple[str, float]]:
    """Return the highest-scoring nonzero terms in a document."""
    _validate_row(doc_index, feature_matrix, top_n, "feature_matrix")
    scores = feature_matrix.iloc[doc_index]
    top_features = scores[scores > 0].sort_values(ascending=False, kind="stable").head(top_n)
    return [(str(feature), round(float(score), 4)) for feature, score in top_features.items()]


def compare_vectorization_methods(documents: List[str]) -> Dict[str, pd.DataFrame]:
    """Compare count and TF-IDF representations of the same preprocessed corpus."""
    _validate_documents(documents)
    return {
        method: analyze_documents(documents, vector_method=method)["vectorization"]["feature_matrix"]
        for method in ("bow", "tfidf")
    }


if __name__ == "__main__":
    # Example usage
    sample_documents = [
        "Natural language processing is amazing and fun to learn.",
        "Machine learning and NLP are related fields in AI.",
        "Deep learning models are powerful for NLP tasks.",
        "Python is great for machine learning and data science."
    ]
    
    print("=" * 80)
    print("INTEGRATED NLP PIPELINE ANALYSIS")
    print("=" * 80)
    
    # Run comprehensive analysis
    results = analyze_documents(
        sample_documents,
        use_lemmatization=True,
        ngram_range=(1, 2),
        vector_method="tfidf"
    )
    
    # Display results
    print("\n1. PREPROCESSING STATISTICS")
    print("-" * 80)
    print(f"Total tokens: {results['preprocessed']['total_tokens']}")
    print(f"Unique tokens: {results['preprocessed']['unique_tokens']}")
    print(f"Average document length: {results['preprocessed']['avg_doc_length']}")
    
    print("\n2. VECTORIZATION")
    print("-" * 80)
    print(f"Method: {results['vectorization']['method'].upper()}")
    print(f"Feature matrix shape: {results['vectorization']['shape']}")
    print(f"Number of features: {len(results['vectorization']['feature_names'])}")
    
    print("\n3. WORD EMBEDDINGS")
    print("-" * 80)
    print(f"Vocabulary size: {results['word_embeddings']['vocabulary_size']}")
    print(f"Vector dimensionality: {results['word_embeddings']['vector_size']}")
    
    print("\n4. N-GRAM ANALYSIS")
    print("-" * 80)
    print(f"Top 5 bigrams:")
    for bigram, count in results['ngram_analysis']['top_bigrams'][:5]:
        print(f"  {bigram}: {count}")
    print(f"Bigram diversity: {results['ngram_analysis']['bigram_diversity']}")
    
    print("\n5. DOCUMENT SIMILARITY")
    print("-" * 80)
    print("Similarity matrix:")
    print(results['document_similarity'])
    
    print("\n6. SIMILAR DOCUMENTS TO DOC_0")
    print("-" * 80)
    similar_docs = find_similar_documents(0, results['document_similarity'], top_n=2)
    for doc_idx, similarity in similar_docs:
        print(f"  Document {doc_idx}: {similarity:.4f}")
    
    print("\n7. TOP KEYWORDS IN DOC_0")
    print("-" * 80)
    keywords = get_document_keywords(0, results['vectorization']['feature_matrix'], top_n=5)
    for keyword, score in keywords:
        print(f"  {keyword}: {score:.4f}")
    
    print("\n8. COMPARISON: BOW vs TF-IDF")
    print("-" * 80)
    comparison = compare_vectorization_methods(sample_documents[:3])
    print("BoW shape:", comparison['bow'].shape)
    print("TF-IDF shape:", comparison['tfidf'].shape)
    
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)
