import numpy as np
from transformers import BertModel, BertTokenizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi
import torch
import json
import random
import ollama
from tqdm import tqdm


def get_text_embedding(text):
    EMBEDDING_MODEL = "nomic-embed-text"
    if not text:
        return []
    try:
        response = ollama.embeddings(model=EMBEDDING_MODEL, prompt=text)
        embedding_vector = response["embedding"]
        return np.array(embedding_vector)
    except Exception as e:
        print(f"Error while calling Ollama: {e}")
        return []


def initialize_student_simulator(num_x, num_concepts):
    binary_matrix = np.random.randint(low=0, high=2, size=(num_x, num_concepts))
    return binary_matrix


def identify_relevant_concepts(
    question_text, student_mastery_array, concept_list, mastery_threshold
):
    question_embedding = get_text_embedding(question_text)

    student_mastered_concepts_text = []
    for i, mastery_score in enumerate(student_mastery_array):
        if mastery_score > mastery_threshold:
            student_mastered_concepts_text.append(concept_list[i])

    if not student_mastered_concepts_text:
        return []

    mastered_concepts_embeddings = [
        get_text_embedding(c) for c in student_mastered_concepts_text
    ]
    similarity_scores = cosine_similarity(
        [question_embedding], mastered_concepts_embeddings
    )[0]

    relevant_concepts = []
    similarity_threshold = 0.5
    for i, score in enumerate(similarity_scores):
        if score > similarity_threshold:
            relevant_concepts.append(student_mastered_concepts_text[i])

    return relevant_concepts


def retrieve_and_update_context(item, relevant_concepts, dataset, method):
    question_text = item["question"]

    dynamic_knowledge_base = []
    for d_item in dataset:
        if (
            d_item.get("concept")
            and d_item["concept"][-1] in relevant_concepts
            and d_item.get("documentation")
        ):
            dynamic_knowledge_base.append(d_item)

    if not dynamic_knowledge_base:
        return ""

    best_match_doc = ""

    if method == "cosine":

        question_embedding = get_text_embedding(question_text)
        max_similarity = -1

        for d_item in dynamic_knowledge_base:
            doc_text = d_item["documentation"]
            doc_embedding = get_text_embedding(doc_text)
            similarity = cosine_similarity([question_embedding], [doc_embedding])[0][0]

            if similarity > max_similarity:
                max_similarity = similarity
                best_match_doc = doc_text

    elif method == "BM":

        tokenized_corpus = [
            doc["documentation"].split(" ") for doc in dynamic_knowledge_base
        ]
        bm25 = BM25Okapi(tokenized_corpus)
        tokenized_query = question_text.split(" ")

        doc_scores = bm25.get_scores(tokenized_query)
        best_match_index = np.argmax(doc_scores)
        best_match_doc = dynamic_knowledge_base[best_match_index]["documentation"]

    else:
        print(f"Unsupported retrieval method: {method}")
        return ""

    if "retrieved_context" not in item or not isinstance(
        item["retrieved_context"], dict
    ):
        item["retrieved_context"] = {}

    item["retrieved_context"][method] = [best_match_doc]

    return best_match_doc


def similar(exam_path, concept_list, student_mastery_array):
    with open(exam_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    mastery_threshold = 0.5

    for doc_id, q in tqdm(enumerate(dataset), total=len(dataset)):
        relevant_concepts_S = identify_relevant_concepts(
            q["question"], student_mastery_array, concept_list, mastery_threshold
        )

        retrieve_and_update_context(q, relevant_concepts_S, dataset, method="cosine")

        retrieve_and_update_context(q, relevant_concepts_S, dataset, method="BM")
    output_path = exam_path
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=4, ensure_ascii=False)


def sample_score_master(Q, response, M):
    num_students, num_questions = response.shape
    num_concepts = Q.shape[1]

    results = []

    for s in range(num_students):
        for j in range(num_concepts):
            related_questions = np.where(Q[:, j] == 1)[0]
            if len(related_questions) == 0:
                continue

            mean_score = response[s, related_questions].mean()
            mastery = M[s, j]

            if mean_score < mastery:

                low_score_questions = [
                    q for q in related_questions if response[s, q] < mastery
                ]
                for q in low_score_questions:
                    results.append(
                        {
                            "student": s,
                            "question": q,
                            "concept": j,
                            "mean_score": float(mean_score),
                            "mastery": float(mastery),
                        }
                    )
    return results
