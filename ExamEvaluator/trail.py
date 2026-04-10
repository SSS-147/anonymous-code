import json
from tqdm import tqdm
import ollama
import re


def local_model_predict(prompt: str, model_name: str, use_chat: bool = False) -> str:
    if use_chat:
        response = ollama.chat(
            model=model_name, messages=[{"role": "user", "content": prompt}]
        )
        text = response["message"]["content"]
    else:
        response = ollama.generate(
            model=model_name, prompt=prompt, options={"temperature": 0.1}
        )
        text = response["response"]

    match = re.search(r"\b([A-D])\b", text.strip())
    if match:
        return match.group(1)
    else:
        print("[!] Warning: Could not extract valid answer from model output:")
        print(text)
        return "E"


def build_evaluation_prompt(
    question: str, choices_str: str, retrieved_documents: str | None = None
) -> str:
    if retrieved_documents is None:
        return (
            "Task: Answer the multiple-choice question.\n\n"
            f"Question:\n{question}\n\n"
            f"Choices:\n{choices_str}\n\n"
            "Constraints:\n"
            "- Return exactly one letter: A, B, C, or D.\n"
            "- Do not provide any explanation.\n\n"
            "Output:\n"
            "Answer:"
        )

    return (
        "Task: Answer the multiple-choice question using only the retrieved reference passages.\n\n"
        f"Question:\n{question}\n\n"
        f"Retrieved Passages:\n{retrieved_documents}\n\n"
        f"Choices:\n{choices_str}\n\n"
        "Constraints:\n"
        "- Base the answer only on the retrieved passages.\n"
        "- Do not use external knowledge.\n"
        "- If passages conflict, prefer the passage that states the relevant fact most directly.\n"
        "- Do not provide any explanation.\n"
        "- Return exactly one letter: A, B, C, or D.\n\n"
        "Output:\n"
        "Answer:"
    )


def trial_exam(
    exam_path: str,
    model_name: str,
    save_path: str,
    retrieved_mode: str = "closed_book",
    icl_mode: int = 0,
    use_chat: bool = False,
):
    with open(exam_path, "r", encoding="utf-8") as f:
        questions = json.load(f)

    total_accuracy = 0
    count = 0

    with open(save_path, "w", encoding="utf-8") as outfile:
        for doc_id, q in tqdm(
            enumerate(questions), total=len(questions), desc=f"Running {model_name}"
        ):
            question = q["question"]
            context_bm25 = "\n".join(q["retrieved_context"].get("BM25", []))
            context_bm = "\n".join(q["retrieved_context"].get("BM", []))
            context_cosine = "\n".join(q["retrieved_context"].get("cosine", []))
            context_open = q.get("documentation", "")
            choices = q["choices"]
            choices_str = "\n".join(choices)
            correct_answer_letter = q["correct_answer"].strip()[0]

            if retrieved_mode == "BM25":
                prompt = build_evaluation_prompt(question, choices_str, context_bm25)
            elif retrieved_mode == "BM":
                prompt = build_evaluation_prompt(question, choices_str, context_bm)
            elif retrieved_mode == "cosine":
                prompt = build_evaluation_prompt(question, choices_str, context_cosine)
            elif retrieved_mode == "open_book":
                prompt = build_evaluation_prompt(question, choices_str, context_open)
            elif retrieved_mode == "closed_book":
                prompt = build_evaluation_prompt(question, choices_str)

            answers = []
            correct_count = 0
            step = 5
            for _ in range(step):
                model_choice = local_model_predict(
                    prompt, model_name, use_chat
                ).strip()[0]
                full_text = next(
                    (c for c in choices if c.strip().startswith(model_choice)), ""
                )
                answers.append({"choice": model_choice, "text": full_text})
                if model_choice == correct_answer_letter:
                    correct_count += 1

            accuracy = round(correct_count / step, 2)
            total_accuracy += accuracy
            count += 1

            record = {
                "doc_id": doc_id,
                "doc": q,
                "model_answers": answers,
                "acc": accuracy,
            }
            outfile.write(json.dumps(record, ensure_ascii=False) + "\n")
    avg_accuracy = round(total_accuracy / count, 4)
    records = {
        "model_name": model_name,
        "model_name": retrieved_mode,
        "accuracy": total_accuracy,
    }

    print(
        f"[✓] Model '{model_name}' Retrieved_mode '{retrieved_mode}' evaluation completed. Average Accuracy: {avg_accuracy * 100:.2f}%"
    )
    return records
