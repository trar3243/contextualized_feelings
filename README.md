# Run the pipeline

Run from the repository root.

## 1. Set up Python

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

- Input: `requirements.txt`.
- Output: `.venv/`.

## 2. Download the data

```bash
bash scripts/01_download.sh
```

- Description: Download the two required POLITISKY24 datasets; requires `wget`.
- Input: Zenodo record `15616911`.
- Outputs under `data/raw/POLITISKY24/`:
  - `llm_annotated_full_user_stance_dataset.parquet`
  - `user_post_history_dataset.parquet`

## 3. Build the dataset

```bash
.venv/bin/python scripts/02_build_dataset.py
```

- Description: Select high-confidence users and filter their authored posts.
- Inputs: The two downloaded Parquet files.
- Outputs under `data/processed/high_confidence_cohort/`:
  - `users.parquet`
  - `filtered_posts.parquet`

## 4. Generate candidate vectors

```bash
.venv/bin/python scripts/03_generate_candidate_vectors.py
```

- Description: Generate per-user Trump/Harris means and isolated-name baselines.
- Input: `data/processed/high_confidence_cohort/filtered_posts.parquet`.
- Outputs:
  - `data/vectors/high_confidence_cohort/user_candidate_vectors.parquet`
  - `data/vectors/baselines/isolated_names/candidate_baselines.npz`

## 5. Generate polarity vectors and validation inputs

Open `Polarity Association Test.ipynb` with the project Python environment and run all cells from the repository root.

- Description: Average training-word vectors and calculate test-word cosine distances.
- Inputs: `Roberta.py`, `pos training.csv`, `neg training.csv`, `pos test.csv`, `neg test.csv`.
- Outputs in the repository root:
  - `pos_training_avg.pt`
  - `neg_training_avg.pt`
  - `pos_file.csv`
  - `neg_file.csv`

## 6. Run the final analysis

```bash
.venv/bin/python scripts/05_analyze.py
```

- Description: Fit separate linear and logistic stance models for Trump and Harris.
- Inputs:
  - `data/vectors/high_confidence_cohort/user_candidate_vectors.parquet`
  - `data/vectors/baselines/isolated_names/candidate_baselines.npz`
  - `pos_training_avg.pt` from step 5
  - `neg_training_avg.pt` from step 5
- Output: `results/stance_regressions.csv`.
- Optional input overrides: `pos_average=PATH` and `neg_average=PATH`.

## Optional: word-list validation in R

- File: `Polarity Regression.Rmd` (not required for the final analysis).
