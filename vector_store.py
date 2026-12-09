import faiss
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer


@st.cache_resource
def load_embedding_model():
    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2",
        token=False,
    )


def build_vector_index(chunks, model):
    """
    Convert text chunks into embeddings and store them in FAISS.
    """
    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    # Normalized vectors + inner product = cosine similarity.
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    return index


def retrieve_chunks(
    question,
    chunks,
    index,
    model,
    top_k=4,
    expanded_question=None,
):
    """
    Find the top-k chunks most similar to the original and expanded question.
    """
    search_questions = [question]
    if (
        expanded_question
        and expanded_question.strip()
        and expanded_question.strip().casefold() != question.strip().casefold()
    ):
        search_questions.append(expanded_question.strip())

    question_embedding = model.encode(
        search_questions,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    question_embedding = np.asarray(
        question_embedding,
        dtype=np.float32,
    )

    number_to_retrieve = min(top_k, len(chunks))

    scores, indices = index.search(
        question_embedding,
        number_to_retrieve,
    )

    candidate_scores = {}

    for query_scores, query_indices in zip(scores, indices):
        for score, idx in zip(query_scores, query_indices):
            if idx < 0:
                continue

            chunk_index = int(idx)
            score = float(score)
            if (
                chunk_index not in candidate_scores
                or score > candidate_scores[chunk_index]
            ):
                candidate_scores[chunk_index] = score

    results = []
    for idx, score in sorted(
        candidate_scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )[:top_k]:
        result = chunks[idx].copy()
        result["score"] = score
        results.append(result)

    return results
