"""Stage 5: regress stance on delta_a separately for Trump and Harris.

USAGE:
    .venv/bin/python scripts/05_analyze.py [name=value ...]

Inputs/defaults (relative to the repository):
    vectors=    data/vectors/high_confidence_cohort/user_candidate_vectors.parquet
    baselines=  data/vectors/baselines/isolated_names/candidate_baselines.npz
    pos_average=  pos_training_avg.pt
    neg_average=  neg_training_avg.pt
    output=     results/stance_regressions.csv

    log_level=    20 (INFO); 10 enables per-post DEBUG logging

Uses stage-3 user means/baselines and the notebook's saved training averages. Reports HC3
standard errors, two-sided confidence intervals, and both two-sided and positive-
direction one-sided p-values. Also reports logistic regression of Favor on delta_a,
with ordinary standard errors, 95% confidence intervals, and two-sided p-values
in logit_ columns. No covariates or Holm correction. Replaces output.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
from scipy.stats import t
from statsmodels.formula.api import logit, ols

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lib.ArgumentParser import ArgumentParser
from lib.Logger import Logger
VECTORS = ROOT / "data/vectors/high_confidence_cohort/user_candidate_vectors.parquet"
BASELINES = ROOT / "data/vectors/baselines/isolated_names/candidate_baselines.npz"
POS_AVERAGE = ROOT / "pos_training_avg.pt"
NEG_AVERAGE = ROOT / "neg_training_avg.pt"
RESULTS = ROOT / "results/stance_regressions.csv"


# All inputs have defaults; no command-line arguments are required.
REQUIRED_ARGUMENTS = []
OPTIONAL_ARGUMENTS = {
    "vectors": VECTORS,
    "baselines": BASELINES,
    "pos_average": POS_AVERAGE,
    "neg_average": NEG_AVERAGE,
    "output": RESULTS,
    "log_level": 20,  # 10=DEBUG, 20=INFO, 30=WARNING
}
g_Arguments = ArgumentParser()
logger = Logger(Path(__file__).stem)


def calculate_delta(user_vectors, baseline, centroids):
    """Input: User vectors, candidate baseline, and positive/negative training means.
    Output: One delta_a value per user.
    Steps: Measure the four cosine distances and subtract the two distance changes.
    """
    logger.print(f"calculate_delta: Calculating cosine-distance deltas for {len(user_vectors):,} users.")
    negative = centroids["neg"].reshape(1, -1)
    positive = centroids["pos"].reshape(1, -1)
    baseline = baseline.astype(np.float64).reshape(1, -1)

    # Baseline distances are constants shared by this candidate's users.
    theta1 = cdist(baseline, negative, metric="cosine")[0, 0]
    theta3 = cdist(baseline, positive, metric="cosine")[0, 0]

    # Contextualized distances vary from user to user.
    theta2 = cdist(user_vectors, negative, metric="cosine")[:, 0]
    theta4 = cdist(user_vectors, positive, metric="cosine")[:, 0]

    delta_negative = theta2 - theta1
    delta_positive = theta4 - theta3
    return delta_negative - delta_positive


def fit_regression(stance, delta):
    """Input: Stance labels (-1/+1) and corresponding delta_a values.
    Output: Regression coefficients, uncertainty, p-values, and R-squared.
    Steps: Check predictor variation, fit intercept + delta, and calculate HC3 tests.
    """
    logger.print(f"fit_regression: Fitting stance ~ delta for {len(stance):,} users with HC3 uncertainty.")
    # This is a regression requirement, not another check of cohort eligibility.
    if len(delta) < 3 or np.ptp(delta) == 0:
        raise ValueError("Regression needs at least three observations and a varying delta")
    observations = pd.DataFrame({"stance": stance, "delta": delta})
    fit = ols("stance ~ delta", data=observations).fit()
    robust = fit.get_robustcov_results(cov_type="HC3", use_t=True)
    interval = robust.conf_int()[1]
    return {
        "n_users": len(delta), "intercept": float(fit.params["Intercept"]), "slope": float(fit.params["delta"]),
        "hc3_standard_error": float(robust.bse[1]),
        "hc3_ci95_lower": float(interval[0]), "hc3_ci95_upper": float(interval[1]),
        "hc3_p_two_sided": float(robust.pvalues[1]),
        "hc3_p_one_sided_positive": float(t.sf(robust.tvalues[1], len(delta) - 2)),
        "ordinary_p_two_sided": float(fit.pvalues["delta"]),
        "ordinary_p_one_sided_positive": float(t.sf(fit.tvalues["delta"], len(delta) - 2)),
        "r_squared": float(fit.rsquared),
    }


def fit_logistic_regression(stance, delta):
    """Input: Stance labels (-1/+1) and corresponding delta_a values.
    Output: Logit intercept, slope, ordinary standard error, 95% CI, and two-sided p.
    Steps: Code Favor as 1 and Against as 0, fit log odds, and collect slope inference.
    """
    logger.print(f"fit_logistic_regression: Fitting Favor log odds ~ delta for {len(stance):,} users with ordinary uncertainty.")
    observations = pd.DataFrame({"favor": (stance == 1).astype(int), "delta": delta})
    fit = logit("favor ~ delta", data=observations).fit(disp=False, cov_type="nonrobust")
    interval = fit.conf_int(alpha=0.05).loc["delta"]
    return {
        "logit_intercept": float(fit.params["Intercept"]),
        "logit_slope": float(fit.params["delta"]),
        "logit_standard_error": float(fit.bse["delta"]),
        "logit_ci95_lower": float(interval.iloc[0]),
        "logit_ci95_upper": float(interval.iloc[1]),
        "logit_p_two_sided": float(fit.pvalues["delta"]),
    }


def analyze(vector_path=VECTORS, baseline_path=BASELINES, pos_average=POS_AVERAGE,
            neg_average=NEG_AVERAGE, output=RESULTS):
    """Input: Saved user means, baselines, notebook training-average tensors, and output path.
    Output: Saved and returned two-row regression report.
    Steps: Load vectors, calculate each candidate's deltas, fit OLS and logit, and save.
    User eligibility and stance coding are already established by stages 2 and 3.
    """
    logger.print("analyze: Running separate Trump and Harris stance regressions.")
    logger.print(f"analyze: Reading user vectors from {vector_path}.")
    users = pd.read_parquet(vector_path)
    logger.print(f"analyze: Reading baselines from {baseline_path}.")
    with np.load(baseline_path) as saved:
        baselines = {candidate: saved[candidate] for candidate in ["Trump", "Harris"]}
    logger.print(f"analyze: Reading positive training average from {pos_average}.")
    positive = torch.load(pos_average, map_location="cpu", weights_only=True)
    logger.print(f"analyze: Reading negative training average from {neg_average}.")
    negative = torch.load(neg_average, map_location="cpu", weights_only=True)
    # Notebook tensors may require gradients; detach before NumPy distance calculations.
    centroids = {"pos": positive.detach().numpy(), "neg": negative.detach().numpy()}

    results = []
    for candidate in ["Trump", "Harris"]:
        logger.print(f"analyze: Calculating deltas and fitting the {candidate} model.")
        candidate_users = users[users["TargetEntity"] == candidate]
        user_vectors = np.array(candidate_users["MeanVector"].tolist(), dtype=np.float64)
        stance = candidate_users["StanceValue"].to_numpy(dtype=float)
        delta = calculate_delta(user_vectors, baselines[candidate], centroids)
        results.append({
            "candidate": candidate,
            **fit_regression(stance, delta),
            **fit_logistic_regression(stance, delta),
        })

    report = pd.DataFrame(results)
    output.parent.mkdir(parents=True, exist_ok=True)
    logger.print(f"analyze: Writing {output}.")
    report.to_csv(output, index=False)
    logger.print(report.to_string(index=False))
    return report


def init():
    """Input: Command-line name=value arguments.
    Output: Initialized global g_Arguments and logging level.
    Steps: Show help if requested, parse declared arguments, and configure logging.
    """
    if "--help" in sys.argv[1:] or "-h" in sys.argv[1:]:
        print(__doc__)
        return False
    logger.print("init: Parsing command-line arguments.")
    g_Arguments.setArguments(sys.argv[1:], REQUIRED_ARGUMENTS, OPTIONAL_ARGUMENTS)
    level = int(g_Arguments.get("log_level"))
    logger.logger.setLevel(level)
    for handler in logger.logger.handlers:
        handler.setLevel(level)
    g_Arguments.printArguments()
    return True


def main():
    """Input: Command-line arguments. Output: This stage's saved files.
    Steps: Initialize global arguments and run the stage.
    """
    if not init():
        return
    logger.print("main: Starting stage.")
    analyze(Path(g_Arguments.get("vectors")), Path(g_Arguments.get("baselines")),
            Path(g_Arguments.get("pos_average")), Path(g_Arguments.get("neg_average")),
            Path(g_Arguments.get("output")))
    logger.print("main: Stage complete.")


if __name__ == "__main__":
    main()
