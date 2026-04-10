# Anonymous Code Repository for Double-Blind Review

This directory is an anonymized code package accompanying a submission under double-blind review. It is intended to help reviewers inspect the implementation of the generation, retrieval, evaluation, and analysis pipeline without exposing author identities or non-essential local artifacts.

## Scope During Review

Included:
- core Python source code for question generation
- retrieval and indexing components
- evaluation scripts and iterative question-update logic
- IRT-based analysis utilities
- comparison scripts associated with the reported experiment family

Excluded:
- author names, affiliations, acknowledgments, and identifying external links
- raw or private datasets
- generated exam data and intermediate artifacts
- experiment outputs, logs, and reports
- platform service code and deployment files
- large model assets and third-party evaluation harnesses
- machine-specific paths, local service commands, and unrelated project materials

## Directory Overview

- `ExamGenerator/`: question generation pipeline
- `RetrievalSystems/`: retrieval, indexing, and context construction
- `LLMServer/`: model wrapper code used by generation scripts
- `ExamEvaluator/`: evaluation and question-revision pipeline
- `ExamAnalysis/`: IRT fitting and analysis utilities
- `exam_main.py`, `exam_iteration_main.py`, `compare_*.py`: main experiment and comparison entry points

## Anonymization Notes

- Prompts in this package were rewritten into neutral templates that preserve task structure, constraints, and output format while removing unnecessary stylistic details.
- Runtime paths and output locations were normalized to generic names such as `outputs/` and `reports/` where applicable.
- `ExamEvaluator/data/` contains only a placeholder note in this review package.
- Some scripts require explicit local paths at runtime because the corresponding data or historical artifacts are intentionally not bundled here.

## Reproduction Notes

This repository is a review-period code package rather than a complete public artifact release.

Typical resources that are intentionally omitted include:
- exam or question JSON files such as `ExamEvaluator/data/sampled_data1.json`
- generated corpora or retrieval indices
- prior run directories referenced by comparison scripts
- local model-serving dependencies
- optional NLP resources such as `en_core_web_sm`

## Review-Period Compliance

This repository is intentionally maintained in anonymous form for double-blind review. During the review period it does not include author-identifying metadata, institutional references, acknowledgments, or non-anonymized external links. A fuller public release can be prepared after the review process if needed.
