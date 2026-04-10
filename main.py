import os
import json
from os.path import abspath, dirname, join
from itertools import product
from datetime import datetime, timezone, timedelta
from tqdm import tqdm
import numpy as np

from ExamEvaluator.trail import trial_exam
from ExamEvaluator.update import update_exam_questions
from ExamEvaluator.similarity import initialize_student_simulator, similar
from ExamAnalysis.fit_irt import (
    make_exam_setting,
    fit_iterative_irt,
    plot_multi_exam_informativeness,
    normtest,
    reject_sample,
    reject_samples,
    convert_numpy_types_recursively,
    average_matrix_rows,
)
from ExamAnalysis.iterative_item_response_models import feature_martix

PROJECT_ROOT = dirname(abspath(__file__))


_CST_TZ = timezone(timedelta(hours=8))
TIMESTAMP = datetime.now(_CST_TZ).strftime("%Y-%m-%d_%H:%M:%S")

config = {
    "exam_path": join(PROJECT_ROOT, "ExamEvaluator", "data", "sampled_data1.json"),
    "output_dir": join(PROJECT_ROOT, "outputs", "multi", TIMESTAMP),
    "llm_models": ["llama2:70b", "llama2:7b", "llama2:13b"],
    "irt_type": 3,
    "retrieved_modes": ["BM25", "BM", "cosine"],
    "icl_modes": [0],
    "max_iterations": 12,
    "removal_ratio": 0.7,
    "norm": True,
    "tag": "minQ",
}


os.makedirs(config["output_dir"], exist_ok=True)
irt_summary_path = join(config["output_dir"], "irt_summary.jsonl")
score_path = join(config["output_dir"], "score.txt")


def main():
    exam_file = config["exam_path"]
    with open(score_path, "w", encoding="utf-8") as f:
        f.write("α:0.6, β:0.2, γ:0.2\n")

    with open(irt_summary_path, "w", encoding="utf-8") as f:
        json.dump({"config": config}, f, ensure_ascii=False)
        f.write("\n")

    multi_estimator_dicts = {}
    q_matrix, concept_list = feature_martix(data_path=config["exam_path"])

    students_master = initialize_student_simulator(3, len(concept_list))
    student_masters = initialize_student_simulator(9, len(concept_list))
    accuracy_filename = f"iteration_accuracy.json"
    result_paths = join(config["output_dir"], accuracy_filename)
    remove = []
    discrimination = []
    with open(result_paths, "w", encoding="utf-8") as outfile:
        for iteration in range(config["max_iterations"]):
            print(f"\n>>> Iteration {iteration + 1}/{config['max_iterations']} <<<")

            students = []
            combinations = list(product(config["llm_models"], config["icl_modes"]))
            combination = list(config["retrieved_modes"])
            i = 0
            for llm_model, icl_mode in tqdm(
                combinations, desc="[1] Running student evaluations"
            ):
                similar(exam_file, concept_list, students_master[i][:])
                print("retrived done")
                i = i + 1
                for retrieved_mode in tqdm(combination):
                    model_tag = f"{llm_model}__{retrieved_mode}__icl{icl_mode}"

                    result_filename = f"iter{iteration + 1}_eval_{model_tag}.json"
                    result_path = join(config["output_dir"], result_filename)

                    record = trial_exam(
                        exam_path=exam_file,
                        model_name=llm_model,
                        save_path=result_path,
                        retrieved_mode=retrieved_mode,
                        icl_mode=icl_mode,
                    )
                    records = {
                        "iteration": iteration,
                        "record": record,
                    }
                    outfile.write(json.dumps(records, ensure_ascii=False) + "\n")

                    setting = make_exam_setting(
                        file_path=result_path,
                        llm_model=llm_model,
                        retrieval=retrieved_mode,
                        icl=icl_mode,
                    )
                    students.append(setting)

            print("[2] Performing IRT analysis to find bad questions...")
            irt_output_prefix = join(config["output_dir"], f"iter{iteration + 1}_irt_")

            (
                estimator_for_exam,
                discriminations,
                bad_question_ids,
                bad_question_dirc,
                num_zeros,
                num_ones,
                item_scores,
                students_masters,
            ) = fit_iterative_irt(
                students=students,
                iteration=iteration,
                irt_type=config["irt_type"],
                output_prefix=irt_output_prefix,
                drop_ratio=config["removal_ratio"],
                sample=config["norm"],
                student_masters=student_masters,
                data_path=config["exam_path"],
                save_path=config["output_dir"],
                q_matrix=q_matrix,
                concept_list=concept_list,
            )
            student_master = average_matrix_rows(student_masters)
            if not config["norm"]:
                if iteration == 0:
                    discrimination = discriminations
                    bad_question_ids, bad_question_dirc = reject_sample(discrimination)
                    remove = bad_question_ids
                else:
                    for i, x in enumerate(remove):
                        discrimination[x] = discriminations[x]
                    bad_question_ids, bad_question_dirc = reject_samples(
                        discrimination, remove
                    )
                    remove = bad_question_ids
                shapiro_stat, shapiro_p, k2_stat, k2_p, within_range = normtest(
                    discrimination
                )
                norm_test = {
                    "Shapiro-Wilk W": shapiro_stat,
                    "Shapiro-Wilk p": shapiro_p,
                    "D’Agostino’s K² k2": k2_stat,
                    "D’Agostino’s K² p": k2_p,
                    "within_range": within_range,
                    "mean": np.mean(discrimination),
                }
                outfile.write(json.dumps(norm_test, ensure_ascii=False) + "\n")

            multi_estimator_dicts.update(estimator_for_exam)
            variances = convert_numpy_types_recursively(item_scores)
            print(f"Data type being written to JSON: {type(variances)}")
            with open(score_path, "a") as f:

                for item in variances:
                    f.write(str(item) + " ")
                f.write("\n")

            with open(irt_summary_path, "a", encoding="utf-8") as f:
                summary_record = {
                    "iteration": iteration + 1,
                    "bad_question_ids": bad_question_ids,
                    "informativeness": np.mean(
                        estimator_for_exam[iteration]["informativeness"]
                    ),
                    "discrimination": np.mean(discriminations),
                    "num_zeros": str(num_zeros),
                    "num_ones": str(num_ones),
                }
                f.write(json.dumps(summary_record, ensure_ascii=False) + "\n")

            if not bad_question_ids:
                print("[✓] No bad questions found. Terminating iteration.")
                break

            with open(exam_file, "r", encoding="utf-8") as f:
                exam_data = json.load(f)

            print("[3] Updating bad questions in the exam...")
            updated_exam = update_exam_questions(
                data=exam_data,
                indices=bad_question_ids,
                discriminations=discriminations,
            )

            updated_exam_path = join(
                config["output_dir"], f"iter{iteration + 1}_updated_exam.json"
            )
            with open(updated_exam_path, "w", encoding="utf-8") as f:
                json.dump(updated_exam, f, ensure_ascii=False, indent=2)

            exam_file = updated_exam_path

    print("[4] Plotting summary informativeness curves...")
    plot_multi_exam_informativeness(
        estimator_dicts=multi_estimator_dicts,
        output_path=join(config["output_dir"], "multi_exam_informativeness.png"),
    )

    print("\n[✓] All iterations completed.")


if __name__ == "__main__":
    main()
