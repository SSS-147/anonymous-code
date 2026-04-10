import logging
from os.path import abspath, dirname
from typing import Dict, List

from tqdm import tqdm
from LLMServer.base_model import BaseLLM

import json

logger = logging.getLogger(__name__)
ROOTPATH = dirname(dirname(abspath(__file__)))


class LLMExamGenerator:
    def __init__(self, step_size: int, task_domain: str, llm_model: BaseLLM):

        self.step_size = step_size
        self.task_domain = task_domain
        self.llm_model = llm_model

    def _make_prompt_body(self, documentation: str) -> str:
        return (
            f"Target Domain: {self.task_domain}\n\n"
            f"Reference Passage:\n{documentation}\n\n"
            "Task:\n"
            "Generate one challenging multiple-choice exam question grounded in the reference passage.\n\n"
            "Requirements:\n"
            "- Keep the question faithful to the reference passage.\n"
            "- Provide exactly four answer choices labeled A), B), C), and D).\n"
            "- Ensure exactly one answer is correct.\n"
            "- Include a concise explanation only if needed for the output format.\n\n"
            "Output Format:\n"
            "Question: {question}\n"
            "A) {candidate A}\n"
            "B) {candidate B}\n"
            "C) {candidate C}\n"
            "D) {candidate D}\n"
            "Correct Answer: {correct answer}\n"
        )

    def make_question_prompt(self, documentation: str) -> str:

        return f"### Human:\n{self._make_prompt_body(documentation)}\n### Assistant:"

    def generate_exam(self, data: List[Dict[str, str]]) -> Dict[int, Dict[str, str]]:

        generated_questions = {}
        for k in tqdm(range(0, len(data), self.step_size)):
            answer = self.llm_model.invoke(
                prompt=self.make_question_prompt(data[k]["text"]), params={}
            )
            generated_questions[k] = {"documentation": data[k], "answer": answer}
        return generated_questions


class ClaudeExamGenerator(LLMExamGenerator):
    def __init__(self, step_size: int, task_domain: str, llm_model: BaseLLM):

        super().__init__(
            step_size=step_size, task_domain=task_domain, llm_model=llm_model
        )

    def make_question_prompt(self, documentation: str) -> str:
        return f"\n\nHuman:\n{self._make_prompt_body(documentation)}\nAssistant:"

    def generate_exam(self, data: List[Dict[str, str]]) -> Dict[int, Dict[str, str]]:

        generated_questions = {}

        with open("data_sample.txt", "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
        with open("data[0]_sample.txt", "w", encoding="utf-8") as f:
            json.dump(data[0], f, indent=4, ensure_ascii=False)
        with open("data[0]_text_sample.txt", "w", encoding="utf-8") as f:
            json.dump(data[0]["text"], f, indent=4, ensure_ascii=False)

        for k in tqdm(range(0, len(data), self.step_size)):
            answer = self.llm_model.invoke(
                prompt=self.make_question_prompt(data[k]["text"])
            )
            generated_questions[k] = {"documentation": data[k], "answer": answer}
        return generated_questions


class TongyiQwenExamGenerator(LLMExamGenerator):
    def __init__(self, step_size: int, task_domain: str, llm_model: BaseLLM):

        super().__init__(
            step_size=step_size, task_domain=task_domain, llm_model=llm_model
        )

    def make_question_prompt(self, documentation: str) -> str:
        return f"\n\nHuman:\n{self._make_prompt_body(documentation)}\nAssistant:"

    def generate_exam(self, data: List[Dict[str, str]]) -> Dict[int, Dict[str, str]]:

        generated_questions = {}
        for k in tqdm(range(0, len(data), self.step_size)):
            answer = self.llm_model.invoke(
                prompt=self.make_question_prompt(data[k]["text"])
            )
            generated_questions[k] = {"documentation": data[k], "answer": answer}
        return generated_questions
