import json
import ollama
import re
from tqdm import tqdm
from typing import Dict, List
import numpy as np

__all__ = ["update_exam_questions"]


def extract_with_patterns(text: str, patterns: List[str]):
    for pattern in patterns:
        try:
            matches = re.findall(pattern, text, re.DOTALL)
            if matches:
                return matches
        except re.error:
            continue
    return None


def parse_generated_outputs(response: str):
    question_patterns = [
        r"Question:(.*?)(?:\n[a-dA-D1-4]\)|\n\n[a-dA-D1-4]\))",
        r"Question 1:(.*?)(?:\n[a-dA-D1-4]\)|\n\n[a-dA-D1-4]\))",
        r"question:(.*?)(?:\n[a-dA-D1-4]\)|\n\n[a-dA-D1-4]\))",
        r"question 1:(.*?)(?:\n[a-dA-D1-4]\)|\n\n[a-dA-D1-4]\))",
        r"documentation:(.*?)(?:\n[a-dA-D1-4]\)|\n\n[a-dA-D1-4]\))",
        r"### Assistant: (.*?)\n",
    ]
    question_matches = extract_with_patterns(response, question_patterns)
    question = question_matches[0].strip() if question_matches else None

    choices_patterns = [
        r"([A-D]\) .*?)(?=$|\n[A-D]\)|\n\n)",
        r"([A-D]\)(?:.|\n)*?)(?=$|\n[A-D]\)|\n\n)",
        r"([A-D]\. .*?)(?=$|\n[A-D]\.|\n)",
        r"([A-D]\.)((?:.|\n)*?)(?=$|\n[A-D]\.|\n)",
        r"([1-4]\) .*?)(?=$|\n[1-4]\)|\n\n)",
        r"([1-4]\)(?:.|\n)*?)(?=$|\n[1-4]\)|\n\n)",
        r"([1-4]\. .*?)(?=$|\n[1-4]\.|\n)",
        r"([1-4]\.)((?:.|\n)*?)(?=$|\n[1-4]\.|\n)",
        r"([a-d]\) .*?)(?=$|\n[a-d]\)|\n\n)",
        r"([a-d]\)(?:.|\n)*?)(?=$|\n[a-d]\)|\n\n)",
        r"([a-d]\. .*?)(?=$|\n[a-d]\.|\n)",
        r"([a-d]\.)((?:.|\n)*?)(?=$|\n[a-d]\.|\n)",
    ]
    choices_matches = extract_with_patterns(response, choices_patterns)
    choices = [match.strip() for match in choices_matches] if choices_matches else None
    choices = (
        choices[:4]
        if choices and len(choices) >= 4 and len(set([c[0] for c in choices[:4]])) == 4
        else None
    )
    choices = (
        choices if choices and min(len(choice) for choice in choices) > 2 else None
    )

    correct_answer_patterns = [
        r"answer:\n\n([A-D1-4a-d])",
        r"answer: ([A-D1-4a-d])",
        r"Answer: ([A-D1-4a-d])",
        r"answer is ([A-D1-4])",
    ]
    correct_answer_key_matches = extract_with_patterns(
        response, correct_answer_patterns
    )
    correct_answer = (
        correct_answer_key_matches[0] if correct_answer_key_matches else None
    )

    return question, choices, correct_answer


def make_question_prompts(
    question: str, documentation: str, choices: list[str], concept: list
):
    return (
        "### Human:\n"
        "Task: Revise the multiple-choice question to increase difficulty and discrimination while keeping it grounded in the provided source material.\n\n"
        f"Reference Passage:\n{documentation}\n\n"
        f"Concept Labels:\n{concept}\n\n"
        f"Original Question:\n{question}\n\n"
        f"Original Choices:\n{choices}\n\n"
        "Requirements:\n"
        "- Keep the topic aligned with the original question.\n"
        "- Base the revised question and all answer choices only on the reference passage and concept labels.\n"
        "- Increase reasoning demand beyond simple recall.\n"
        "- Emphasize concept distinctions, relationships, or applied understanding.\n"
        "- Make distractors plausible for partially prepared learners.\n"
        "- Ensure exactly one answer is fully correct.\n"
        "- Provide exactly four answer choices labeled A), B), C), and D).\n\n"
        "Output Format:\n"
        "Question: {revised question text}\n"
        "A) {candidate A text}\n"
        "B) {candidate B text}\n"
        "C) {candidate C text}\n"
        "D) {candidate D text}\n"
        "Correct Answer: {Letter of correct answer}) {Correct candidate text}\n"
        "### Assistant:"
    )


def make_question_prompt(
    question: str, documentation: str, choices: list[str], concept: list
):
    return (
        "### Human:\n"
        "Task: Revise the multiple-choice question to reduce difficulty while keeping it grounded in the provided source material.\n\n"
        f"Reference Passage:\n{documentation}\n\n"
        f"Concept Labels:\n{concept}\n\n"
        f"Original Question:\n{question}\n\n"
        f"Original Choices:\n{choices}\n\n"
        "Requirements:\n"
        "- Keep the topic aligned with the original question.\n"
        "- Base the revised question and all answer choices only on the reference passage and concept labels.\n"
        "- Reduce reasoning demand and make the question easier to interpret.\n"
        "- Favor key definitions, direct principles, or straightforward applications.\n"
        "- Avoid ambiguous wording and overly subtle distractors.\n"
        "- Ensure exactly one answer is fully correct.\n"
        "- Provide exactly four answer choices labeled A), B), C), and D).\n\n"
        "Output Format:\n"
        "Question: {revised question text}\n"
        "A) {candidate A text}\n"
        "B) {candidate B text}\n"
        "C) {candidate C text}\n"
        "D) {candidate D text}\n"
        "Correct Answer: {Letter of correct answer}) {Correct candidate text}\n"
        "### Assistant:"
    )


def generate_new_question_and_choices(
    question: str, documentation: str, choices: list[str], concept: list
) -> str:
    prompt = make_question_prompts(question, documentation, choices, concept)
    response = ollama.generate(
        model="qwen2.5:7b", prompt=prompt, options={"temperature": 0.9}
    )
    return response["response"]


def generate_new_question_and_choice(
    question: str, documentation: str, choices: list[str], concept: list
) -> str:
    prompt = make_question_prompt(question, documentation, choices, concept)
    response = ollama.generate(
        model="qwen2.5:7b", prompt=prompt, options={"temperature": 0.9}
    )
    return response["response"]


def update_exam_questions(
    data: List[Dict], indices: List[int], discriminations: list
) -> List[Dict]:
    u = np.mean(discriminations)
    for index in tqdm(indices):
        if 0 <= index < len(data):
            item = data[index]
            discrimination = discriminations[index]

            if discrimination - u <= 0:
                response = generate_new_question_and_choice(
                    item["question"],
                    item["documentation"],
                    item["choices"],
                    item["concept"],
                )
                new_question, new_choices, correct_answer = parse_generated_outputs(
                    response
                )
                if new_question and new_choices and correct_answer:
                    item["question"] = new_question
                    item["choices"] = new_choices
                    item["correct_answer"] = correct_answer
            else:
                response = generate_new_question_and_choice(
                    item["question"],
                    item["documentation"],
                    item["choices"],
                    item["concept"],
                )
                new_question, new_choices, correct_answer = parse_generated_outputs(
                    response
                )
                if new_question and new_choices and correct_answer:
                    item["question"] = new_question
                    item["choices"] = new_choices
                    item["correct_answer"] = correct_answer
    return data
