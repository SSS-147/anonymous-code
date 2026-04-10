import json
import matplotlib.pyplot as plt
import numpy as np
from ExamAnalysis.item_response_models import BaseItemResponseModel, ExamSetting
from scipy.optimize import minimize
from sklearn.metrics import mean_squared_error
import seaborn as sns
from typing import List, Dict, Tuple, Iterable, Optional
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
import os

_PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_EXAM_DATA_PATH = os.path.join(
    _PACKAGE_ROOT, "ExamEvaluator", "data", "sampled_data1.json"
)
_DEFAULT_SAMPLE_DATA_PATH = os.path.join(
    _PACKAGE_ROOT, "ExamEvaluator", "data", "sampled_data.json"
)


def analyze_item_prediction_consistency(
    student_master: np.ndarray,
    response_matrix: np.ndarray,
    q_martix: np.ndarray,
    student_names: Optional[List[str]] = None,
    save_dir: Optional[str] = None,
) -> Tuple[pd.DataFrame, np.ndarray, Dict]:
    n_students, n_concepts = student_master.shape
    n_items = response_matrix.shape[1]

    q_matrix_t = q_martix.T

    predicted_mastery_raw = student_master @ q_matrix_t

    concepts_per_item = q_martix.sum(axis=1)

    safe_concepts_per_item = np.where(concepts_per_item == 0, 1, concepts_per_item)

    predicted_mastery_norm = (
        predicted_mastery_raw / safe_concepts_per_item[np.newaxis, :]
    )

    valid_item_mask = concepts_per_item > 0

    valid_pred = predicted_mastery_norm[:, valid_item_mask]
    valid_resp = response_matrix[:, valid_item_mask]

    pred_flat = valid_pred.flatten()
    resp_flat = valid_resp.flatten()
    corr_overall, p_val_overall = pearsonr(pred_flat, resp_flat)

    student_correlations_data = []
    for i, name in enumerate(student_names):

        pred_vec = predicted_mastery_norm[i, valid_item_mask]
        resp_vec = response_matrix[i, valid_item_mask]

        if len(pred_vec) > 1 and np.std(pred_vec) > 0 and np.std(resp_vec) > 0:
            r, p = pearsonr(pred_vec, resp_vec)
            student_correlations_data.append(
                {"student_name": name, "Correlation (r)": r, "P-Value": p}
            )
        else:
            student_correlations_data.append(
                {"student_name": name, "Correlation (r)": np.nan, "P-Value": np.nan}
            )

    student_consistency_df = pd.DataFrame(student_correlations_data).set_index(
        "student_name"
    )

    overall_stats = {
        "overall_correlation": corr_overall,
        "overall_p_value": p_val_overall,
        "num_valid_item_pairs": len(pred_flat),
        "num_invalid_items": n_items - np.sum(valid_item_mask),
    }

    if save_dir:
        try:
            parent_dir = os.path.dirname(save_dir.rstrip("/\\"))
            os.makedirs(parent_dir, exist_ok=True)

            consistency_path = save_dir + "student_prediction_consistency.csv"
            student_consistency_df.to_csv(consistency_path, encoding="utf-8")
            print(
                f"Student consistency results (r and p-values) saved to: {consistency_path}"
            )

            predicted_df = pd.DataFrame(
                predicted_mastery_norm,
                index=student_names,
                columns=[f"Item_{i+1}" for i in range(n_items)],
            )
            predicted_path = save_dir + "predicted_item_mastery.csv"
            predicted_df.to_csv(predicted_path, encoding="utf-8")
            print(f"Predicted item mastery saved to: {predicted_path}")

        except Exception as e:
            print(f"Error while saving files: {e}")
    return student_consistency_df, predicted_mastery_norm, overall_stats


def analyze_chapter_performance(
    student_master: np.ndarray,
    discrimination: Iterable[float],
    questions: List[Dict],
    concept_list: List[str],
    *,
    weight_by_discrimination: bool = True,
    agg: str = "mean",
    chapter_key: str = "concept",
    chapter_level: int = -2,
    concept_level: int = -1,
    min_items_per_chapter: int = 1,
    student_names: Optional[List[str]] = None,
    save_dir: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:

    student_master = np.asarray(student_master, dtype=float)
    n_students, n_concepts = student_master.shape
    discrimination = np.asarray(list(discrimination), dtype=float)

    if student_names is None:
        student_names = [f"Student_{i+1}" for i in range(n_students)]
    if len(student_names) != n_students:
        raise ValueError(
            "student_names length must match the number of rows in student_master."
        )

    if not isinstance(questions, list) or len(questions) == 0:
        raise ValueError("questions must be a non-empty list.")

    concept_to_idx = {c: i for i, c in enumerate(concept_list)}

    rows = []
    for qid, q in enumerate(questions):
        chain = q.get(chapter_key, None)
        if not isinstance(chain, (list, tuple)) or len(chain) == 0:
            rows.append((qid, None, None, np.nan, "missing_chain"))
            continue

        try:
            chapter = chain[chapter_level] if len(chain) >= abs(chapter_level) else None
        except Exception:
            chapter = None
        try:
            concept = chain[concept_level]
        except Exception:
            concept = None

        disc = np.nan
        if qid < len(discrimination) and np.isfinite(discrimination[qid]):
            disc = float(discrimination[qid])

        issue = None
        if chapter is None:
            issue = "missing_chapter"
        if concept is None:
            issue = "missing_concept"

        rows.append((qid, chapter, concept, disc, issue))

    df_q = pd.DataFrame(
        rows, columns=["qid", "chapter", "concept", "discrimination", "issue"]
    )

    per_question_vectors = {}
    skipped_no_concept_map = 0
    for _, r in df_q.iterrows():
        qid = int(r.qid)
        concept = r.concept
        if concept not in concept_to_idx:
            skipped_no_concept_map += 1
            continue
        c_idx = concept_to_idx[concept]
        vec = student_master[:, c_idx].astype(float)
        if weight_by_discrimination and np.isfinite(r.discrimination):
            vec = vec * r.discrimination
        per_question_vectors[qid] = vec

    chapter_to_vectors: Dict[str, List[np.ndarray]] = {}
    for _, r in df_q.iterrows():
        if pd.isna(r.chapter):
            continue
        qid = int(r.qid)
        if qid in per_question_vectors:
            chapter_to_vectors.setdefault(r.chapter, []).append(
                per_question_vectors[qid]
            )

    stats = []
    for ch, vecs in chapter_to_vectors.items():
        stats.append(
            {"chapter": ch, "n_items": len(vecs),}
        )

    chapter_to_vectors = {
        ch: vs
        for ch, vs in chapter_to_vectors.items()
        if len(vs) >= min_items_per_chapter
    }

    chapter_scores: Dict[str, np.ndarray] = {}
    for ch, vecs in chapter_to_vectors.items():
        mat = np.stack(vecs, axis=0)
        if agg == "mean":
            chapter_scores[ch] = mat.mean(axis=0)
        elif agg == "sum":
            chapter_scores[ch] = mat.sum(axis=0)
        else:
            raise ValueError("agg only supports 'mean' or 'sum'.")

    if len(chapter_scores) == 0:

        chapter_df = pd.DataFrame(columns=student_names)
    else:
        chapter_df = pd.DataFrame.from_dict(
            {ch: v for ch, v in chapter_scores.items()},
            orient="index",
            columns=student_names,
        ).sort_index()

    total_items = len(df_q)
    items_with_vectors = len(per_question_vectors)
    items_no_concept_map = skipped_no_concept_map
    items_missing_chain = int((df_q.issue == "missing_chain").sum())
    items_missing_chapter = int((df_q.issue == "missing_chapter").sum())
    items_missing_concept = int((df_q.issue == "missing_concept").sum())

    stats_df = pd.DataFrame(stats).set_index("chapter").sort_index()
    if not stats_df.empty:
        stats_df["kept_after_filter"] = stats_df["n_items"] >= min_items_per_chapter

    overall = pd.DataFrame(
        {
            "n_items": [total_items],
            "mapped_items": [items_with_vectors],
            "no_concept_mapping": [items_no_concept_map],
            "kept_after_filter": [np.nan],
        },
        index=["__overall__"],
    )
    stats_df = pd.concat([stats_df, overall], axis=0, sort=False)

    if save_dir:
        try:
            parent_dir = os.path.dirname(save_dir.rstrip("/\\"))
            os.makedirs(parent_dir, exist_ok=True)

            chapter_path = save_dir + "chapter_performance.csv"
            chapter_df.to_csv(chapter_path, encoding="utf-8")
            print(f"Chapter performance results saved to: {chapter_path}")

            stats_path = save_dir + "chapter_performance_stats.csv"
            stats_df.to_csv(stats_path, encoding="utf-8")
            print(f"Chapter statistics saved to: {stats_path}")

        except Exception as e:
            print(f"Error while saving files: {e}")

    return chapter_df, stats_df


def feature_martix(data_path: str = _DEFAULT_EXAM_DATA_PATH, ids: int = -1):
    try:
        with open(data_path, "r", encoding="utf-8") as f:
            all_data = json.load(f)
        print(
            f"Successfully loaded data file: {data_path}, {len(all_data)} records total."
        )
    except FileNotFoundError:
        print(
            f"Error: file '{data_path}' not found. Please check the path and filename."
        )
        exit()
    except json.JSONDecodeError:
        print(f"Error: file '{data_path}' is not valid JSON.")
        exit()

    all_last_concepts = []
    for record in all_data:
        if (
            "concept" in record
            and isinstance(record["concept"], list)
            and record["concept"]
        ):
            all_last_concepts.append(record["concept"][ids])
        else:
            print(
                f"Warning: record ID {record.get('id', 'unknown')}: field 'concept' is invalid or empty; skipping."
            )
    if not all_last_concepts:
        print(
            "Error: failed to extract any concepts from the data. The Q matrix will be empty."
        )
        Q_matrix = np.zeros((len(all_data), 0), dtype=int)
        unique_concepts = []
        concept_to_index = {}
    else:
        unique_concepts = sorted(list(set(all_last_concepts)))
        concept_to_index = {concept: i for i, concept in enumerate(unique_concepts)}

        num_data = len(all_data)
        num_concepts = len(unique_concepts)

        Q_matrix = np.zeros((num_data, num_concepts), dtype=int)

        for i, record in enumerate(all_data):
            if (
                "concept" in record
                and isinstance(record["concept"], list)
                and record["concept"]
            ):
                last_concept = record["concept"][-1]
                if last_concept in concept_to_index:
                    col_index = concept_to_index[last_concept]
                    Q_matrix[i, col_index] = 1
    print(Q_matrix.shape)
    return Q_matrix, unique_concepts


def sample_id(data_path: str = _DEFAULT_SAMPLE_DATA_PATH):

    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    ids_array = [item["id"] for item in data]
    return ids_array


class IterativeHierarchicalItemResponseModel(BaseItemResponseModel):
    def __init__(self, students: List[ExamSetting], irt_model_type: int):

        super().__init__(students=students, irt_model_type=irt_model_type)
        self.Q_matrix, self.unique_concepts = feature_martix()

        if self.Q_matrix is None or self.Q_matrix.ndim != 2:
            raise ValueError(
                "Q_matrix must be a NumPy array with shape (num_items, num_concepts)."
            )

        self.num_concepts = self.Q_matrix.shape[1]
        self.num_theta_params = self.num_students * self.num_concepts

    def compute_theta(self, theta_params: np.array) -> np.array:

        concept_masteries = theta_params.reshape(self.num_students, self.num_concepts)
        theta_s_i = np.zeros((self.num_students, self.num_items))
        for s in range(self.num_students):
            for i in range(self.num_items):

                item_concepts_required = self.Q_matrix[i, :]

                student_concept_masteries = concept_masteries[s, :]

                theta_s_i[s, i] = np.sum(
                    student_concept_masteries * item_concepts_required
                )

        return theta_s_i

    def hierarchical_neg_log_likelihood(self, params: np.array) -> float:

        a = params[: self.num_items]
        b = params[self.num_items : 2 * self.num_items]
        c = params[2 * self.num_items : 3 * self.num_items]
        theta_s_i = self.compute_theta(theta_params=params[3 * self.num_items :])

        likelihood = 0
        for i in range(self.num_items):
            p = self.irt_model(theta=theta_s_i[:, i], a=a[i], b=b[i], c=c[i])
            likelihood += np.sum(
                self.data[:, i] * np.log(p) + (1 - self.data[:, i]) * np.log(1 - p)
            )

        return -likelihood

    def _fit(self, initial_guess: np.array, params_bounds: List) -> Dict[str, np.array]:

        result = minimize(
            self.hierarchical_neg_log_likelihood,
            initial_guess,
            method="L-BFGS-B",
            bounds=[elem for bounds in params_bounds for elem in bounds],
        )
        final_theta_params_flat = result.x[3 * self.num_items :]
        final_theta_s_i = self.compute_theta(theta_params=final_theta_params_flat)
        concept_masteries_estimated = final_theta_params_flat.reshape(
            self.num_students, self.num_concepts
        )
        return {
            "discrimination": result.x[: self.num_items],
            "difficulty": result.x[self.num_items : 2 * self.num_items],
            "guessing": result.x[2 * self.num_items : 3 * self.num_items],
            "theta_params_flat": final_theta_params_flat,
            "concept_masteries": concept_masteries_estimated,
            "concepts_master": concept_masteries_estimated.T,
            "theta_s_i": final_theta_s_i,
        }

    def _get_params_bounds(self) -> List:

        return [
            [(0.1, 4) for _ in range(self.num_items)],
            [(-3, 5) for _ in range(self.num_items)],
            [(0.0, 0.5) for _ in range(self.num_items)],
            [(0.0, 1.0) for _ in range(self.num_theta_params)],
        ]

    def fit(self, n_steps: int = 2, drop_ratio: float = 0.1) -> Dict[str, np.array]:

        estimator_dict = {}

        initial_guess = np.concatenate(
            [
                np.ones(self.num_items),
                np.zeros(self.num_items),
                np.full(self.num_items, 0.25),
                np.full(self.num_theta_params, 0.5),
            ]
        )

        params = self._fit(
            initial_guess=initial_guess, params_bounds=self._get_params_bounds()
        )

        print(self.data, self.data.shape)
        estimator_dict[0] = params
        indexs = []

        for step in range(1, n_steps):

            percentile_value = np.percentile(params["discrimination"], drop_ratio)
            print(percentile_value, "\n")
            max_value = np.max(params["discrimination"])
            index_max = [
                k for k, v in enumerate(params["discrimination"]) if v == max_value
            ]

            indices_to_remove = [
                k
                for k, v in enumerate(params["discrimination"])
                if v <= percentile_value
            ]
            adjust_index = [index + len(indexs) for index in indices_to_remove]
            print(adjust_index)
            self.num_items -= len(indices_to_remove)
            indexs.extend(adjust_index)

            updated_guess = np.concatenate(
                [
                    np.delete(params["discrimination"], indices_to_remove),
                    np.delete(params["difficulty"], indices_to_remove),
                    np.delete(params["guessing"], indices_to_remove),
                    params["theta_params_flat"],
                ]
            )

            params = self._fit(
                initial_guess=updated_guess, params_bounds=self._get_params_bounds()
            )

            estimator_dict[step] = params

        return estimator_dict

    def compute_stats(self, estimator: Dict[str, np.array]):

        theta_s_i = estimator["theta_s_i"]

        rmse_val = [
            np.sqrt(
                mean_squared_error(
                    self.data[:, i],
                    self.irt_model(
                        a=estimator["discrimination"][i],
                        b=estimator["difficulty"][i],
                        c=estimator["guessing"][i],
                        theta=theta_s_i[:, i],
                    ),
                )
            )
            for i in range(len(estimator["discrimination"]))
        ]

        rmse_val_moy = [
            np.sqrt(
                mean_squared_error(
                    self.data[:, i], np.full(self.num_students, self.data[:, i].mean())
                )
            )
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
                "Theta_s_i (Student-Item Abilities)": get_mean_std(
                    estimator["theta_s_i"]
                ),
            },
            "Concept Masteries": {
                concept_name: get_mean_std(estimator["concept_masteries"][:, idx])
                for idx, concept_name in enumerate(self.unique_concepts)
            },
            "All Students' Concept Masteries": {
                stud.name: estimator["concept_masteries"][s_idx, :].tolist()
                for s_idx, stud in enumerate(self.students)
            },
            "RMSE": {
                "IRT Pred": get_mean_std(rmse_val),
                "Mean Pred Baseline": get_mean_std(rmse_val_moy),
            },
        }

        return stats

    def plot_iterative_informativeness(
        self,
        estimator_dict: Dict[str, Dict[str, np.array]],
        iteration: str,
        save_path: str = None,
        font_size: int = 18,
    ) -> None:

        plt.rcParams.update({"font.size": font_size})
        fig, ax = plt.subplots(figsize=(12, 8))

        for step, estimator in estimator_dict.items():
            informativeness = self.get_informativeness(estimator=estimator)
            plot_theta_values = np.linspace(-3, 3, informativeness.shape[0])
            ax.plot(plot_theta_values, informativeness, label=f"Step {step}")
            print(
                f"Step {step} average informativeness: {np.mean(informativeness):.4f}"
            )

            for k, student_theta_vector in enumerate(estimator["concept_masteries"]):
                avg_concept_mastery = np.mean(student_theta_vector)
                color = ["red", "green", "blue", "purple", "orange"][k % 5]
                ax.scatter(avg_concept_mastery, 0, marker="x", color=color, s=100)

        ax.set_title(
            f"Exam Information Curve - {iteration} - {self.irt_model_type}PL Model (Concept-based)"
        )
        ax.set_xlabel("Average Concept Mastery / Representative Theta")
        ax.set_ylabel("Fisher Information")
        ax.legend()
        ax.grid(True)
        max_info = max(
            np.max(self.get_informativeness(e)) for e in estimator_dict.values()
        )
        ax.set_ylim(0, max_info * 1.1)
        plt.tight_layout()
        plt.xlim(-0.1, 1.1)
        if save_path:
            plt.savefig(save_path)

    def count_zeros_and_ones(matrix) -> dict:
        if not isinstance(matrix, np.ndarray):
            raise TypeError("Input must be a NumPy array.")

        num_zeros = np.sum(matrix == 0)
        num_ones = np.sum(matrix == 1)

        return {"zeros": num_zeros, "ones": num_ones}

    def get_informativeness(self, estimator: Dict[str, np.array]) -> np.array:

        a = estimator["discrimination"]
        b = estimator["difficulty"]
        c = estimator["guessing"]

        theta_values_for_info_curve = np.linspace(0.01, 0.99, 100)

        test_information = np.zeros_like(theta_values_for_info_curve)
        for i in range(len(a)):
            theta_values_for_plot = np.linspace(-3, 3, 100)

            p = self.irt_model(theta=theta_values_for_plot, a=a[i], b=b[i], c=c[i])
            information_i = (a[i] ** 2 * (p - c[i]) ** 2) / ((1 - p) ** 2 * p)

            information_i = np.nan_to_num(information_i, nan=0.0, posinf=0.0)

            test_information += information_i

        test_information = test_information / len(a)

        return test_information

    def compute_statss(self, estimator: Dict[str, np.array]):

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

    def plot_iterative_informativenes(
        self,
        estimator_dict: Dict[str, Dict[str, np.array]],
        iteration: str,
        save_path: str = None,
        font_size: int = 18,
    ) -> None:

        plt.rcParams.update({"font.size": font_size})

        fig, ax = plt.subplots(figsize=(12, 8))

        colors = ["red", "green", "blue", "purple", "orange"]
        for step, estimator in estimator_dict.items():
            informativeness = self.get_informativeness(estimator=estimator)
            theta_values = np.linspace(-3, 3, len(estimator["discrimination"]))
            ax.plot(theta_values, informativeness, label=f"Step {step}")

            print("average: ", np.mean(informativeness))

            for k, theta in enumerate(estimator["theta"]):
                color = colors[k % len(colors)]
                ax.scatter(theta, 0, marker="x", color=color)

        ax.set_title(
            f"Exam Information Curve - {iteration} - {self.irt_model_type}PL Model"
        )
        ax.set_xlabel("Theta (Ability)")
        ax.set_ylabel("Fisher Information")
        ax.legend()
        ax.grid(True)
        ax.grid(True)

        plt.tight_layout()
        plt.xlim(-3, 3)
        if save_path:
            plt.savefig(save_path)

    def get_informativenes(self, estimator: Dict[str, np.array]) -> np.array:

        a = estimator["discrimination"]
        b = estimator["difficulty"]
        c = estimator["guessing"]
        theta_values = np.linspace(-3, 3, len(a))
        test_information = np.zeros_like(theta_values)
        for i in range(len(a)):
            p = self.irt_model(theta=theta_values, a=a[i], b=b[i], c=c[i])
            information = a[i] ** 2 * p * (1 - p)
            test_information += information

        test_information = test_information / len(a)

        return test_information
