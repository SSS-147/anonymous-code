import glob
import json
from dataclasses import dataclass


from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
from ExamAnalysis.bloom_taxonomy_model import categorize_question
from scipy.optimize import minimize
from sklearn.metrics import mean_squared_error


@dataclass
class ExamSetting:
    llm: str
    retrieval: str
    icl: int
    name: str
    path_pattern: str

    def find_file_path(self) -> str:

        matching_files = glob.glob(self.path_pattern)

        if matching_files is None or matching_files == []:
            raise ValueError(f"Incorrect path pattern {self.path_pattern}")

        return matching_files[0]

    @property
    def exists(self) -> bool:

        matching_files = glob.glob(self.path_pattern)

        return matching_files is not None and matching_files != []

    @property
    def data_path(self) -> str:
        return self.find_file_path()


class BaseItemResponseModel:
    def __init__(self, students: List[ExamSetting], irt_model_type: int):

        self.students = [stud for stud in students if stud.exists]
        self.irt_model_type = irt_model_type
        assert self.irt_model_type in [
            1,
            2,
            3,
        ], "Specify correct IRT model, among 1PL, 2PL or 3PL"
        self.data = np.array(
            [
                [elem["acc"] for elem in self.load_data(exam_setting.data_path)]
                for exam_setting in self.students
            ]
        )

        self.num_students = self.data.shape[0]
        self.num_items = self.data.shape[1]
        self.num_concepts = 0
        self.Q_matrix = None
        self.llm_map = {
            llm: index
            for index, llm in enumerate(set([student.llm for student in self.students]))
        }
        self.retrieval_map = {
            llm: index
            for index, llm in enumerate(
                set([student.retrieval for student in self.students])
            )
        }
        self.num_icl = 3
        self.num_llm = len(self.llm_map)
        self.num_retrieval = len(self.retrieval_map)
        self.num_theta_params = (
            len(self.llm_map) + len(self.retrieval_map) + self.num_icl
        )

    def load_data(self, data_path):
        with open(data_path, "r") as f:
            data = [json.loads(line) for line in f]

        return data

    def load_datas(self, data_path):
        with open(data_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        return data

    def irt_1pl(self, theta: np.array, b: float) -> float:
        return 1 / (1 + np.exp(-(theta - b)))

    def irt_2pl(self, theta: np.array, a: float, b: float) -> float:
        return 1 / (1 + np.exp(-a * (theta - b)))

    def irt_3pl(self, theta: np.array, a: float, b: float, c: float) -> float:
        return c + ((1 - c) / (1 + np.exp(-a * (theta - b))))

    def irt_model(self, theta: np.array, a: float, b: float, c: float) -> float:

        if self.irt_model_type == 1:

            return self.irt_1pl(theta, b)

        elif self.irt_model_type == 2:

            return self.irt_2pl(theta, a, b)

        else:

            return self.irt_3pl(theta, a, b, c)

    def plot(
        self,
        estimator: Dict[str, np.array],
        exam_model: str,
        save_path: str = None,
        font_size: int = 18,
    ) -> None:

        plt.rcParams.update({"font.size": font_size})

        model_list = [student.name for student in self.students]

        a = estimator["discrimination"]
        b = estimator["difficulty"]
        c = estimator["guessing"]

        theta_values = np.linspace(-3, 3, len(a))

        fig, axs = plt.subplots(2, 2, figsize=(24, 16))

        for i in range(len(a)):
            p = self.irt_model(theta=theta_values, a=a[i], b=b[i], c=c[i])
            axs[0, 0].plot(theta_values, p, label=f"Item {i+1}")

        colors = ["red", "green", "blue", "purple", "orange"]

        for k, theta in enumerate(estimator["theta"]):
            color = colors[k % len(colors)]
            axs[0, 0].scatter(theta, 0, marker="x", color=color)

        axs[0, 0].set_title(
            f"Question Characteristic Curves - {exam_model} Exam - {self.irt_model_type}PL Model"
        )
        axs[0, 0].set_xlabel("Theta (Ability)")
        axs[0, 0].set_ylabel("Probability of Correct Answer")
        plt.legend()
        plt.xlim(-3, 3)
        axs[0, 0].grid(True)

        for i in range(len(a)):
            p = self.irt_model(theta=theta_values, a=a[i], b=b[i], c=c[i])
            information = a[i] ** 2 * p * (1 - p)
            axs[0, 1].plot(theta_values, information, label=f"Item {i+1}")

        colors = ["red", "green", "blue", "purple", "orange"]

        for k, theta in enumerate(estimator["theta"]):
            color = colors[k % len(colors)]
            axs[0, 1].scatter(theta, 0, marker="x", color=color)

        axs[0, 1].set_title(
            f"Question Information Curves - {exam_model} Exam - {self.irt_model_type}PL Model"
        )
        axs[0, 1].set_xlabel("Theta (Ability)")
        axs[0, 1].set_ylabel("Fisher Information")
        plt.legend()
        plt.xlim(-3, 3)
        axs[0, 1].grid(True)

        questions = [
            elem["doc"]["question"]
            for elem in self.load_data(self.students[0].data_path)
        ]

        print(len(questions), "147", len(a))

        test_information = 0
        for i in range(len(a)):
            p = self.irt_model(theta=theta_values, a=a[i], b=b[i], c=c[i])
            information = a[i] ** 2 * p * (1 - p)
            test_information += information
        print(len(test_information), "\nall information: ", test_information)
        axs[1, 0].plot(
            theta_values, test_information / len(a), label=f"Average [{len(a)}]"
        )
        test_information = 0
        for question_mark in ["Which", "What", "How", "When", "Why", "Where"]:
            test_information = np.zeros_like(theta_values)

            n_items = 0
            for i in range(len(a)):
                if question_mark.lower() in questions[i].lower():
                    n_items += 1
                    p = self.irt_model(theta=theta_values, a=a[i], b=b[i], c=c[i])
                    information = a[i] ** 2 * p * (1 - p)
                    test_information += information
            if n_items > 0:
                axs[1, 0].plot(
                    theta_values,
                    test_information / n_items,
                    label=f"{question_mark} [{n_items}]",
                )
            print(
                question_mark.lower(),
                ": ",
                test_information.shape,
                "\n",
                test_information,
            )

        colors = ["red", "green", "blue", "purple", "orange"]

        for k, theta in enumerate(estimator["theta"]):
            color = colors[k % len(colors)]
            axs[1, 0].scatter(theta, 0, marker="x", color=color)

        axs[1, 0].set_title(
            f"Exam Information Curve  - {exam_model} Exam - {self.irt_model_type}PL Model"
        )
        axs[1, 0].set_xlabel("Theta (Ability)")
        axs[1, 0].set_ylabel("Fisher Information")
        axs[1, 0].legend()
        plt.xlim(-3, 3)
        axs[1, 0].grid(True)

        questions_taxonomy = [
            categorize_question(elem["doc"]["question"])
            for elem in self.load_data(self.students[0].data_path)
        ]

        test_information = np.zeros_like(theta_values)

        for i in range(len(a)):
            p = self.irt_model(theta=theta_values, a=a[i], b=b[i], c=c[i])
            information = a[i] ** 2 * p * (1 - p)
            test_information += information
        axs[1, 1].plot(
            theta_values, test_information / len(a), label=f"Average [{len(a)}]"
        )

        for taxonomy in [
            "Remembering",
            "Understanding",
            "Applying",
            "Analyzing",
            "Evaluating",
            "Creating",
            "Uncategorized",
        ]:
            test_information = np.zeros_like(theta_values)

            n_items = 0
            for i in range(len(a)):
                if taxonomy in questions_taxonomy[i]:
                    n_items += 1
                    p = self.irt_model(theta=theta_values, a=a[i], b=b[i], c=c[i])
                    information = a[i] ** 2 * p * (1 - p)
                    test_information += information
            if n_items > 0:
                axs[1, 1].plot(
                    theta_values,
                    test_information / n_items,
                    label=f"{taxonomy} [{n_items}]",
                )
            print(taxonomy, ": ", test_information, "\n")

        colors = ["red", "green", "blue", "purple", "orange"]

        for k, theta in enumerate(estimator["theta"]):
            color = colors[k % len(colors)]
            axs[1, 1].scatter(theta, 0, marker="x", color=color)

        axs[1, 1].set_title(
            f"Exam Information Curve  - {exam_model} Exam - {self.irt_model_type}PL Model"
        )
        axs[1, 1].set_xlabel("Theta (Ability)")
        axs[1, 1].set_ylabel("Fisher Information")
        axs[1, 1].legend()
        plt.xlim(-3, 3)
        axs[1, 1].grid(True)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path)

        print("the result has been saved at", save_path)


class ItemResponseModel(BaseItemResponseModel):
    def __init__(self, students: List[ExamSetting], irt_model_type: int):

        super().__init__(students=students, irt_model_type=irt_model_type)

    def neg_log_likelihood(self, params: np.array) -> float:
        a = params[: self.num_items]
        b = params[self.num_items : 2 * self.num_items]
        c = params[2 * self.num_items : 3 * self.num_items]
        theta = params[3 * self.num_items :]

        likelihood = 0
        for i in range(self.num_items):
            p = self.irt_model(theta=theta, a=a[i], b=b[i], c=c[i])
            likelihood += np.sum(
                self.data[:, i] * np.log(p) + (1 - self.data[:, i]) * np.log(1 - p)
            )

        return -likelihood

    def fit(self) -> Dict[str, np.array]:

        initial_guess = np.concatenate(
            [
                np.ones(self.num_items),
                np.zeros(self.num_items),
                np.full(self.num_items, 0.25),
                np.zeros(self.num_students),
            ]
        )

        params_bounds = [
            [(0.5, 1.5) for _ in range(self.num_items)],
            [(0.01, 1) for _ in range(self.num_items)],
            [(0.2, 0.4) for _ in range(self.num_items)],
            [(-3, 3) for _ in range(self.num_students)],
        ]

        result = minimize(
            self.neg_log_likelihood,
            initial_guess,
            method="L-BFGS-B",
            bounds=[elem for bounds in params_bounds for elem in bounds],
        )

        return {
            "discrimination": result.x[: self.num_items],
            "difficulty": result.x[self.num_items : 2 * self.num_items],
            "guessing": result.x[2 * self.num_items : 3 * self.num_items],
            "theta": result.x[3 * self.num_items :],
        }

    def compute_stats(self, estimator: Dict[str, np.array]):

        rmse_val = [
            np.sqrt(
                mean_squared_error(
                    self.data[:, i],
                    self.irt_model(
                        a=estimator["discrimination"][i],
                        b=estimator["difficulty"][i],
                        c=estimator["guessing"][i],
                        theta=estimator["theta"],
                    ),
                )
            )
            for i in range(len(estimator["discrimination"]))
        ]
        rmse_val_moy = [
            np.sqrt(mean_squared_error(self.data[:, i], self.data.mean(axis=1)))
            for i in range(len(estimator["discrimination"]))
        ]

        def get_mean_std(array: np.array) -> Dict[str, float]:
            return {"mean": np.mean(array), "std": np.std(array)}

        stats = {
            "Mean Exam accuracy": {
                "mean": 100 * self.data.mean(),
                "std": 100 * self.data.mean(axis=1).std(),
            },
            "Estimators": {
                "Discrimination (a)": get_mean_std(estimator["discrimination"]),
                "Difficulty (b)": get_mean_std(estimator["difficulty"]),
                "Guessing (c)": get_mean_std(estimator["guessing"]),
                "Theta": get_mean_std(estimator["theta"]),
            },
            "All Thetas": {
                stud.name: f"{estimator['theta'][i]:.02f} (Acc: {self.data.mean(axis=1)[i]:.02f})"
                for i, stud in enumerate(self.students)
            },
            "RMSE": {
                "IRT Pred": get_mean_std(rmse_val),
                "Mean Pred Baseline": get_mean_std(rmse_val_moy),
            },
        }

        return stats


class HierarchicalItemResponseModel(BaseItemResponseModel):
    def __init__(self, students: List[ExamSetting], irt_model_type: int):

        super().__init__(students=students, irt_model_type=irt_model_type)

    def compute_theta(self, theta_params: np.array) -> np.array:

        llm_params = theta_params[: self.num_llm]
        retrieval_params = theta_params[
            self.num_llm : self.num_llm + self.num_retrieval
        ]
        icl_params = theta_params[self.num_llm + self.num_retrieval :]

        return np.array(
            [
                (
                    llm_params[self.llm_map[model.llm]]
                    + retrieval_params[self.retrieval_map[model.retrieval]]
                    + icl_params[model.icl]
                )
                for model in self.students
            ]
        )

    def hierarchical_neg_log_likelihood(self, params: np.array) -> float:
        a = params[: self.num_items]
        b = params[self.num_items : 2 * self.num_items]
        c = params[2 * self.num_items : 3 * self.num_items]
        theta = self.compute_theta(theta_params=params[3 * self.num_items :])

        likelihood = 0
        for i in range(self.num_items):
            p = self.irt_model(theta=theta, a=a[i], b=b[i], c=c[i])
            likelihood += np.sum(
                self.data[:, i] * np.log(p) + (1 - self.data[:, i]) * np.log(1 - p)
            )

        return -likelihood

    def fit(self) -> Dict[str, np.array]:

        initial_guess = np.concatenate(
            [
                np.ones(self.num_items),
                np.zeros(self.num_items),
                np.full(self.num_items, 0.25),
                np.zeros(self.num_theta_params),
            ]
        )

        params_bounds = [
            [(0.5, 1.5) for _ in range(self.num_items)],
            [(0.01, 1) for _ in range(self.num_items)],
            [(0.2, 0.4) for _ in range(self.num_items)],
            [(-3, 3) for _ in range(self.num_theta_params)],
        ]

        result = minimize(
            self.hierarchical_neg_log_likelihood,
            initial_guess,
            method="L-BFGS-B",
            bounds=[elem for bounds in params_bounds for elem in bounds],
        )

        return {
            "discrimination": result.x[: self.num_items],
            "difficulty": result.x[self.num_items : 2 * self.num_items],
            "guessing": result.x[2 * self.num_items : 3 * self.num_items],
            "theta_params": result.x[3 * self.num_items :],
            "theta": self.compute_theta(result.x[3 * self.num_items :]),
        }

    def compute_stats(self, estimator: Dict[str, np.array]):

        llm_params = estimator["theta_params"][: self.num_llm]
        retrieval_params = estimator["theta_params"][
            self.num_llm : self.num_llm + self.num_retrieval
        ]
        icl_params = estimator["theta_params"][self.num_llm + self.num_retrieval :]

        rmse_val = [
            np.sqrt(
                mean_squared_error(
                    self.data[:, i],
                    self.irt_model(
                        a=estimator["discrimination"][i],
                        b=estimator["difficulty"][i],
                        c=estimator["guessing"][i],
                        theta=estimator["theta"],
                    ),
                )
            )
            for i in range(len(estimator["discrimination"]))
        ]
        rmse_val_moy = [
            np.sqrt(mean_squared_error(self.data[:, i], self.data.mean(axis=1)))
            for i in range(len(estimator["discrimination"]))
        ]

        def get_mean_std(array: np.array) -> Dict[str, float]:
            return {"mean": np.mean(array), "std": np.std(array)}

        stats = {
            "Mean Exam accuracy": {
                "mean": 100 * self.data.mean(),
                "std": 100 * self.data.mean(axis=1).std(),
            },
            "Estimators": {
                "Discrimination (a)": get_mean_std(estimator["discrimination"]),
                "Difficulty (b)": get_mean_std(estimator["difficulty"]),
                "Guessing (c)": get_mean_std(estimator["guessing"]),
                "Theta": get_mean_std(estimator["theta"]),
            },
            "Theta": {
                "LLM": {
                    k: f"{llm_params[i]:.02f} [+ {llm_params[i]-llm_params[0]:.02f}]"
                    for k, i in self.llm_map.items()
                },
                "Retrieval": {
                    k: f"{retrieval_params[i]:.02f} [+ {retrieval_params[i]-retrieval_params[0]:.02f}]"
                    for k, i in self.retrieval_map.items()
                },
                "ICL": {
                    f"ICL@{k}": f"{icl_params[k]:.02f} [+ {icl_params[k]-icl_params[0]:.02f}]"
                    for k in range(self.num_icl)
                },
            },
            "All Thetas": {
                stud.name: f"{estimator['theta'][i]:.02f} (Acc: {self.data.mean(axis=1)[i]:.02f})"
                for i, stud in enumerate(self.students)
            },
            "RMSE": {
                "IRT Pred": get_mean_std(rmse_val),
                "Mean Pred Baseline": get_mean_std(rmse_val_moy),
            },
        }

        return stats
