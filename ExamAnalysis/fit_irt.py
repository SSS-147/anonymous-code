import json
from os.path import abspath, dirname
import numpy as np
from typing import Dict, List, Any, Union, Optional, Tuple
import matplotlib.pyplot as plt
import os
import pandas as pd
from ExamAnalysis.item_response_models import ExamSetting
from ExamAnalysis.iterative_item_response_models import (
    IterativeHierarchicalItemResponseModel,
    analyze_chapter_performance,
    analyze_item_prediction_consistency,
)
from scipy.stats import norm
from scipy import stats
from scipy.stats import pearsonr, spearmanr, kendalltau
import seaborn as sns
from collections import Counter


def convert_numpy_types_recursively(obj: Any) -> Any:
    if isinstance(
        obj,
        (
            np.int_,
            np.intc,
            np.intp,
            np.int8,
            np.int16,
            np.int32,
            np.int64,
            np.uint8,
            np.uint16,
            np.uint32,
            np.uint64,
        ),
    ):
        return int(obj)
    elif isinstance(obj, (np.float_, np.float16, np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):

        return {k: convert_numpy_types_recursively(v) for k, v in obj.items()}
    elif isinstance(obj, list):

        return [convert_numpy_types_recursively(elem) for elem in obj]
    else:
        return obj


def reject_sample(data_array):
    u = np.mean(data_array)
    data = data_array - u
    abnormal_data_hist = []
    normal_data_hist = []
    abnormal_indices_hist = []
    for i, x in enumerate(data):
        p = norm.pdf(x, loc=0, scale=1)
        rand_val = np.random.rand()
        if rand_val < p:
            normal_data_hist.append(x + u)
        else:
            abnormal_data_hist.append(x + u)
            abnormal_indices_hist.append(i)

    return abnormal_indices_hist, abnormal_data_hist


def reject_samples(data_array, datas):
    u = np.mean(data_array)
    data = data_array - u
    abnormal_data_hist = []
    normal_data_hist = []
    abnormal_indices_hist = []
    for i, x in enumerate(datas):
        p = norm.pdf(data[x], loc=0, scale=1)
        rand_val = np.random.rand()
        if rand_val < p:
            normal_data_hist.append(x + u)
        else:
            abnormal_data_hist.append(data[x] + u)
            abnormal_indices_hist.append(x)

    return abnormal_indices_hist, abnormal_data_hist


def normtest(data_array):

    shapiro_stat, shapiro_p = stats.shapiro(data_array - np.mean(data_array))
    print(f"Shapiro-Wilk test: W = {shapiro_stat:.4f}, p = {shapiro_p:.4f}")

    k2_stat, k2_p = stats.normaltest(data_array - np.mean(data_array))
    print(f"D’Agostino’s K² test: K2 = {k2_stat:.4f}, p = {k2_p:.4f}")

    mean_val = np.mean(data_array)
    std_val = np.std(data_array)
    print("mean: ", mean_val, "std: ", std_val)
    mean = data_array - mean_val
    z_scores = (data_array - mean_val) / std_val
    within_range = np.sum(np.abs(mean) <= std_val) / len(z_scores)
    return shapiro_stat, shapiro_p, k2_stat, k2_p, within_range


def get_mastery_items(
    fitted_estimator, Q_matrix, lower_bound: float = 0.4, upper_bound: float = 0.6
):
    if not (0.0 <= lower_bound <= upper_bound <= 1.0):
        raise ValueError(
            "Mastery bounds must be within [0.0, 1.0], and lower_bound must be less than or equal to upper_bound."
        )

    concept_masteries = fitted_estimator["concept_masteries"]
    result = np.zeros(46)

    average_concept_masteries = np.mean(concept_masteries, axis=0)
    print(average_concept_masteries.shape)
    desired_concept_indices = np.where(
        (average_concept_masteries >= lower_bound)
        & (average_concept_masteries <= upper_bound)
    )[0]
    for idx, d in enumerate(desired_concept_indices):
        result[d] = 1
    results = np.zeros(100)
    print(
        f"\n--- Searching for questions associated with concepts whose average mastery falls within [{lower_bound:.2f}, {upper_bound:.2f}] ---"
    )

    for x in range(Q_matrix.shape[0]):
        for y in range(Q_matrix.shape[1]):
            if result[y] == 1 and Q_matrix[x][y] == 1:
                results[x] = 1
    removed_indices = [idx for idx, d in enumerate(results) if d == 1]
    return removed_indices


def calculate_item_scores(
    q_matrix,
    item_discrimination,
    concept_mastery,
    alpha,
    beta,
    gamma,
    drop_ratio,
    students: Optional[List[ExamSetting]] = None,
) -> tuple[list[int], list[float], np.ndarray]:
    num_items = q_matrix.shape[0]
    d1 = item_discrimination

    concept_variances = np.var(concept_mastery, axis=0)

    d2 = q_matrix @ concept_variances.reshape(-1, 1)

    d3 = np.ones((num_items, 1), dtype=float)

    if students:

        doc_acc_sum = np.zeros(num_items, dtype=float)
        doc_acc_count = np.zeros(num_items, dtype=int)

        for setting in students:
            try:
                with open(setting.path_pattern, "r", encoding="utf-8") as eval_file:
                    for line in eval_file:
                        if not line.strip():
                            continue
                        record = json.loads(line)
                        doc_id = record.get("doc_id")
                        if doc_id is None:
                            continue
                        try:
                            doc_idx = int(doc_id)
                        except (TypeError, ValueError):
                            continue
                        if doc_idx < 0 or doc_idx >= num_items:

                            continue

                        doc = record.get("doc", {}) or {}
                        retrieved_ctx = doc.get("retrieved_context", {})
                        contexts = (
                            retrieved_ctx.get(setting.retrieval, [])
                            if isinstance(retrieved_ctx, dict)
                            else []
                        )
                        if not contexts:

                            continue

                        acc = record.get("acc")
                        if isinstance(acc, (int, float)):
                            doc_acc_sum[doc_idx] += float(acc)
                            doc_acc_count[doc_idx] += 1
            except FileNotFoundError:
                print(
                    f"[!] Missing evaluation file for {setting.name}: {setting.path_pattern}"
                )
            except json.JSONDecodeError:
                print(
                    f"[!] Failed to parse evaluation file for {setting.name}: {setting.path_pattern}"
                )

        covered_mask = doc_acc_count > 0
        if np.any(covered_mask):
            d3_values = np.ones(num_items, dtype=float)
            d3_values[covered_mask] = (
                doc_acc_sum[covered_mask] / doc_acc_count[covered_mask]
            )
            d3 = d3_values.reshape(-1, 1)

    print(f"Item scores for this round:\nd1={d1},\n d2={d2},\n d3={d3}")

    item_scores = alpha * d1.reshape(-1, 1) + beta * d2 + gamma * d3
    min_val = np.min(item_scores)
    max_val = np.max(item_scores)
    threshold = min_val + (max_val - min_val) * drop_ratio
    removed_indices = [idx for idx, d in enumerate(item_scores) if d <= threshold]
    removed_score = [d for idx, d in enumerate(item_scores) if d <= threshold]
    return removed_indices, removed_score, item_scores


def plot_concept_masteries_heatmap(
    concept_masterie: np.ndarray,
    student_names: List[str] = None,
    concept_names: List[str] = None,
    iteration: str = None,
    cmap: str = "viridis",
    figsize: tuple = (12, 8),
    save_path: str = None,
):
    num_students, num_concepts = concept_masterie.shape

    if student_names is None:
        student_labels = [f"Student {i+1}" for i in range(num_students)]
    else:
        if len(student_names) != num_students:
            print(
                "Warning: student_names length does not match the number of students; default labels will be used."
            )
            student_labels = [f"Student {i+1}" for i in range(num_students)]
        else:
            student_labels = student_names

    if concept_names is None:
        concept_labels = [f"Concept {i+1}" for i in range(num_concepts)]
    else:
        if len(concept_names) != num_concepts:
            print(
                "Warning: concept_names length does not match the number of concepts; default labels will be used."
            )
            concept_labels = [f"Concept {i+1}" for i in range(num_concepts)]
        else:
            concept_labels = concept_names

    concept_labels = [f"Concept {i+1}" for i in range(num_concepts)]
    plt.figure(figsize=figsize)
    sns.heatmap(
        concept_masterie,
        cmap=cmap,
        annot=False,
        fmt=".2f",
        linewidths=0.1,
        linecolor="lightgray",
        cbar_kws={"label": "Concept Mastery"},
        xticklabels=concept_labels,
        yticklabels=student_labels,
    )
    title = f"students_concept_masteries_heatmap"
    plt.title(title)
    plt.xlabel("Concepts")
    plt.ylabel("Students")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        print(f"Heatmap saved to: {save_path}")


def average_matrix_rows(matrix):
    i, j = matrix.shape

    reshaped_matrix = matrix.reshape(3, 3, j)

    new_matrix = reshaped_matrix.mean(axis=1)
    print(new_matrix.shape)
    return new_matrix


def analyze_prediction_consistency(
    student_master: np.ndarray,
    response_matrix: np.ndarray,
    student_names: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, np.ndarray, Dict]:

    student_masters = student_master.flatten()
    response_matrixs = response_matrix.flatten()
    n_students, n_concepts = student_master.shape
    corr_overall, p_val_overall = pearsonr(student_masters, response_matrixs)
    print(corr_overall, " ", p_val_overall)

    student_correlations_data = []
    for i, name in enumerate(student_names):

        pred_vec = student_master[i]
        resp_vec = response_matrix[i]

        r, p = pearsonr(pred_vec, resp_vec)
        student_correlations_data.append(
            {"student_name": name, "Correlation (r)": r, "P-Value": p}
        )
        print("student_name: ", name, "Correlation (r): ", r, "P-Value: ", p)


def make_exam_setting(
    file_path: str, llm_model: str, retrieval: str = "closed_book", icl: int = 0
):
    return ExamSetting(
        path_pattern=file_path,
        llm=llm_model,
        retrieval=retrieval,
        icl=icl,
        name=f"{llm_model}_{retrieval}_{icl}",
    )


def plot_multi_exam_informativeness(
    estimator_dicts: Dict[int, Dict[str, np.array]],
    output_path: str,
    font_size: int = 18,
) -> None:

    plt.rcParams.update({"font.size": font_size})
    fig, ax = plt.subplots(figsize=(12, 8))
    for iteration, estimators in estimator_dicts.items():
        informativeness = estimators["informativeness"]
        theta_values = np.linspace(-3, 3, len(informativeness))
        ax.plot(theta_values, informativeness, label=f"Iteration {iteration + 1}")

    ax.legend()

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path)


def consistency_check(q_martix, concept_masters, response_martix):
    for i in range(len(concept_masters)):
        for j in range(len(concept_masters[0])):
            if concept_masters[i][j] >= 0.55:
                concept_masters[i][j] = 1
            else:
                concept_masters[i][j] = 0
    martix_1 = q_martix @ concept_masters.T
    martix_2 = martix_1.T - response_martix
    num_zero = np.sum(martix_2 == 0)
    return round(num_zero / (martix_2.size), 4)


def fit_iterative_irt(
    students: list[ExamSetting],
    iteration: int,
    irt_type: int,
    output_prefix: str,
    drop_ratio: float,
    sample: bool,
    student_masters,
    data_path,
    save_path,
    q_matrix,
    concept_list,
) -> tuple[list[int], dict[str, dict[str, np.array]]]:

    irt_model = IterativeHierarchicalItemResponseModel(
        students=students, irt_model_type=irt_type
    )
    estimator_dict = irt_model.fit(n_steps=1, drop_ratio=drop_ratio)
    params = estimator_dict[0]
    print(irt_model.unique_concepts)

    stats = irt_model.compute_stats(estimator=params)

    output_datas = {
        "stats": stats,
        "params": {
            "discrimination": params["discrimination"].tolist(),
            "difficulty": params["difficulty"].tolist(),
            "guessing": params["guessing"].tolist(),
            "theta": params["theta_params_flat"].tolist(),
        },
    }

    output_data = {
        "stats": stats,
        "params": {
            "discrimination": params["discrimination"].tolist(),
            "difficulty": params["difficulty"].tolist(),
            "guessing": params["guessing"].tolist(),
            "concept_masteries": params["concept_masteries"].tolist(),
            "theta_s_i": params["theta_s_i"].tolist(),
        },
    }
    with open(f"{output_prefix}_params.json", "w") as f:
        json.dump(output_data, f, indent=2)

    a_array = np.array(params["discrimination"])
    discrimination = params["discrimination"]

    removed_indices, removed_dirc, item_scores = calculate_item_scores(
        irt_model.Q_matrix,
        a_array,
        params["concept_masteries"],
        0.6,
        0.2,
        0.2,
        drop_ratio,
        students=students,
    )

    def _collect_should_fail_items(
        setting: ExamSetting, acc_threshold: float = 0.6
    ) -> set[int]:
        indices: set[int] = set()
        try:
            with open(setting.path_pattern, "r", encoding="utf-8") as eval_file:
                for line in eval_file:
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    doc_id = record.get("doc_id")
                    doc = record.get("doc", {}) or {}
                    retrieved_ctx = doc.get("retrieved_context", {})
                    contexts = (
                        retrieved_ctx.get(setting.retrieval, [])
                        if isinstance(retrieved_ctx, dict)
                        else []
                    )
                    acc = record.get("acc")

                    if (
                        doc_id is not None
                        and contexts
                        and isinstance(acc, (int, float))
                        and acc < acc_threshold
                    ):
                        indices.add(int(doc_id))
        except FileNotFoundError:
            print(
                f"[!] Missing evaluation file for {setting.name}: {setting.path_pattern}"
            )
        except json.JSONDecodeError:
            print(
                f"[!] Failed to parse evaluation file for {setting.name}: {setting.path_pattern}"
            )
        return indices

    should_fail_sets = [_collect_should_fail_items(setting) for setting in students]
    if should_fail_sets:

        common_should_fail_items = (
            set.intersection(*should_fail_sets) if all(should_fail_sets) else set()
        )
    else:
        common_should_fail_items = set()
    common_should_fail_indices = sorted(common_should_fail_items)
    print("\n--------shouldn't failed problems----------")
    print("list:", common_should_fail_indices)
    print("length:", len(common_should_fail_indices))

    with open(f"{output_prefix}removed.json", "w") as f:
        json.dump(removed_indices, f, indent=2)

    print("deleted:", removed_indices)

    shound_fail_but_not_removed = sorted(
        set(common_should_fail_indices) - set(removed_indices)
    )
    print("diff:", shound_fail_but_not_removed)

    print("concepts: ")
    total_concepts = dict()
    for doc_id in common_should_fail_indices:
        cols = np.where(q_matrix[doc_id] == 1)[0]
        concepts = [concept_list[j] for j in cols]
        print(f"doc: {doc_id}, concepts: {concepts}")
        total_concepts[doc_id] = concepts

    concept_to_docs = {}
    for doc_id, concepts in total_concepts.items():
        for concept in concepts:
            concept_to_docs.setdefault(concept, []).append(doc_id)

    concept_counts = {c: len(docs) for c, docs in concept_to_docs.items()}
    duplicate_concepts = {c: cnt for c, cnt in concept_counts.items() if cnt > 1}

    print("Duplicate concepts and their counts:")
    if duplicate_concepts:
        for concept, cnt in sorted(duplicate_concepts.items(), key=lambda x: -x[1]):
            print(
                f"{concept}: {cnt} times, appears in question IDs: {concept_to_docs[concept]}"
            )
    else:
        print("No duplicate concepts.")

    print("deleted concepts:")
    for doc_id in removed_indices:
        cols = np.where(q_matrix[doc_id] == 1)[0]
        concepts = [concept_list[j] for j in cols]
        print(f"doc: {doc_id}, concepts: {concepts}")

    print("--------------------------------------------")

    print(
        "Checking whether the model concepts and Q matrix match the external inputs: "
    )
    try:
        model_q = np.array(irt_model.Q_matrix)
    except Exception as e:
        print(f"[!] Unable to access irt_model.Q_matrix: {e}")
    else:
        external_q = np.array(q_matrix)
        if model_q.shape != external_q.shape:
            print("[!] Q matrix shape mismatch")
            print("irt_model.Q_matrix.shape:", model_q.shape)
            print("external q_matrix.shape:", external_q.shape)
            print("irt_model.Q_matrix:", model_q)
            print("external q_matrix:", external_q)
        elif np.array_equal(model_q, external_q):
            print("Confirmed identical")
        else:
            print("[!] Q matrix contents differ")
            print("irt_model.Q_matrix:", model_q)
            print("external q_matrix:", external_q)
            diff_idx = np.where(model_q != external_q)
            sample_pairs = list(zip(diff_idx[0].tolist(), diff_idx[1].tolist()))[:10]
            print("Example differing positions (up to the first 10):", sample_pairs)

    try:
        model_concepts = list(irt_model.unique_concepts)
    except Exception as e:
        print(f"[!] Unable to access irt_model.unique_concepts: {e}")
    else:
        external_concepts = list(concept_list)
        if len(model_concepts) != len(external_concepts):
            print("[!] Concept list length mismatch")
            print("irt_model.unique_concepts.length:", len(model_concepts))
            print("external concept_list.length:", len(external_concepts))
            print("irt_model.unique_concepts:", model_concepts)
            print("external concept_list:", external_concepts)
        elif model_concepts == external_concepts:
            print("Concept lists confirmed identical")
        else:
            print("[!] Concept list contents differ")
            print("irt_model.unique_concepts:", model_concepts)
            print("external concept_list:", external_concepts)

            diff_indices = [
                i
                for i, (a, b) in enumerate(zip(model_concepts, external_concepts))
                if a != b
            ]
            sample_diff = diff_indices[:10]
            print(
                "Example differing positions (index, model, external), up to the first 10:"
            )
            for i in sample_diff:
                print(i, model_concepts[i], external_concepts[i])
    print("------------------------------------")

    informativeness = irt_model.get_informativeness(params)

    irt_model.plot_iterative_informativeness(
        estimator_dict=estimator_dict,
        iteration=f"Iteration_{iteration + 1}",
        save_path=f"{output_prefix}informativeness_plot.png",
    )

    if not isinstance(params["concept_masteries"], np.ndarray):
        raise TypeError("Input must be a NumPy array.")
    num_zeros = np.sum(params["concept_masteries"] == 0)
    num_ones = np.sum(params["concept_masteries"] == 1)
    variances = np.var(params["concept_masteries"], axis=0)
    print("zeros: ", num_zeros, "ones: ", num_ones)
    print("-" * 30)
    students = [s.name for s in irt_model.students]

    print("-" * 30)
    concept_masteries = params["concept_masteries"]
    print(concept_masteries.shape)
    plot_concept_masteries_heatmap(
        concept_masterie=concept_masteries,
        student_names=students,
        concept_names=irt_model.unique_concepts,
        iteration=f"Iteration_{iteration + 1}",
        save_path=f"{output_prefix}concept_masteries_heatmap.png",
    )

    students_masters = concept_masteries
    print(consistency_check(irt_model.Q_matrix, student_masters, irt_model.data))

    (
        student_corr_df,
        predicted_mastery_matrix,
        overall_stats,
    ) = analyze_item_prediction_consistency(
        student_master=students_masters,
        response_matrix=irt_model.data,
        q_martix=irt_model.Q_matrix,
        student_names=students,
        save_dir=output_prefix,
    )
    print("## Overall Consistency Analysis (Model Predictive Ability)\n")

    print(
        f"Global correlation (all students and all questions): {overall_stats['overall_correlation']:.4f}"
    )
    print(f"P-value: {overall_stats['overall_p_value']:.2e}")
    print(f"Number of valid data points: {overall_stats['num_valid_item_pairs']}")
    print(
        "\n**Interpretation:** The closer the global correlation is to +1, the more accurately the MIRT model predicts student responses."
    )
    print("## Per-Student Prediction Consistency\n")

    print(student_corr_df)
    print(
        "\n**Interpretation:** Each student's correlation coefficient measures how well that student's predicted mastery vector matches the actual response vector. Higher values indicate stronger explanatory power of the MIRT model for that student."
    )

    with open(data_path, "r", encoding="utf-8") as f:
        questions_data = json.load(f)
    chapter_performance_df, stats_df = analyze_chapter_performance(
        student_master=student_masters,
        discrimination=discrimination,
        questions=questions_data,
        concept_list=irt_model.unique_concepts,
        weight_by_discrimination=True,
        agg="mean",
        min_items_per_chapter=1,
        save_dir=output_prefix,
    )
    print("--- Chapter Performance Matrix (chapter_performance_df) ---")
    print(chapter_performance_df)

    print("\n--- Chapter Statistics (stats_df) ---")
    print(stats_df)

    estimator_for_exam = {
        iteration: {
            "informativeness": informativeness,
            "discrimination": params["discrimination"],
            "difficulty": params["difficulty"],
            "guessing": params["guessing"],
            "theta": params["theta_params_flat"],
        }
    }

    return (
        estimator_for_exam,
        discrimination,
        removed_indices,
        removed_dirc,
        num_zeros,
        num_ones,
        item_scores,
        students_masters,
    )
