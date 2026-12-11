"""Stage 2: build the final cohort directly from the two raw datasets.

USAGE:
    .venv/bin/python scripts/02_build_dataset.py [name=value ...]

Inputs/defaults (relative to the repository):
    raw_dir=     data/raw/POLITISKY24
    output_dir=  data/processed/high_confidence_cohort

    log_level=    20 (INFO); 10 enables per-post DEBUG logging

Reads llm_annotated_full_user_stance_dataset.parquet and
user_post_history_dataset.parquet. Writes users.parquet and filtered_posts.parquet.
Fixed filters: Favor/Against and confidence >= 0.90 for both candidates; no
reposts/quotes; whole-word Trump/Harris mention; at most 512 tokens with specials.
Rerunning replaces the outputs. This is where user/post eligibility is checked.
"""
import os
from pathlib import Path
import sys
import re

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lib.ArgumentParser import ArgumentParser
from lib.Logger import Logger
RAW = ROOT / "data/raw/POLITISKY24"
COHORT = ROOT / "data/processed/high_confidence_cohort"
os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
PATTERN = re.compile(r"\b(?:Trump|Harris)\b", re.IGNORECASE)


# All inputs have defaults; no command-line arguments are required.
REQUIRED_ARGUMENTS = []
OPTIONAL_ARGUMENTS = {
    "raw_dir": RAW,
    "output_dir": COHORT,
    "log_level": 20,  # 10=DEBUG, 20=INFO, 30=WARNING
}
g_Arguments = ArgumentParser()
logger = Logger(Path(__file__).stem)


def select_users(stance_file, confidence=0.90):
    """Input: Raw stance file and minimum confidence (default 0.90).
    Output: One DataFrame row per eligible user, with both labels/confidences.
    Steps: Separate candidate labels, join by user, and apply the four conditions.
    """
    logger.print(f"select_users: Reading {stance_file}; selecting labels with confidence >= {confidence}.")
    labels = pd.read_parquet(
        stance_file,
        columns=["UserId", "TargetEntity", "StanceLabel", "ConfidenceLevel"],
        dtype_backend="pyarrow",
    )
    trump = labels[labels["TargetEntity"] == "Trump"].drop(columns="TargetEntity")
    harris = labels[labels["TargetEntity"] == "Harris"].drop(columns="TargetEntity")
    trump = trump.rename(columns={"StanceLabel": "TrumpStance", "ConfidenceLevel": "TrumpConfidence"})
    harris = harris.rename(columns={"StanceLabel": "HarrisStance", "ConfidenceLevel": "HarrisConfidence"})
    users = trump.merge(harris, on="UserId", validate="one_to_one")

    eligible = (
        users["TrumpStance"].isin(["Favor", "Against"])
        & users["HarrisStance"].isin(["Favor", "Against"])
        & (users["TrumpConfidence"] >= confidence)
        & (users["HarrisConfidence"] >= confidence)
    )
    columns = ["UserId", "TrumpStance", "HarrisStance", "TrumpConfidence", "HarrisConfidence"]
    return users.loc[eligible, columns].sort_values("UserId").reset_index(drop=True)


def filter_posts(posts, users, tokenizer):
    """Input: A DataFrame of raw posts, eligible users, and the tokenizer backend.
    Output: Filtered posts and the number excluded for exceeding 512 tokens.
    Steps: Select authors, exclude reposts/quotes, find names, clean spaces, count tokens.
    """
    logger.print(f"filter_posts: Filtering {len(posts):,} posts by author, post type, mentions, and token length.", level=10)
    posts = posts[posts["UserId"].isin(users["UserId"])]
    posts = posts[(posts["IsRepost"] == False) & (posts["IsQuote"] == False)]

    # Python regex preserves whole-word matching, including around Unicode text.
    mentions_candidate = posts["Content"].astype(object).str.contains(PATTERN, na=False)
    posts = posts.loc[mentions_candidate].copy()

    # Collapse repeated spaces without changing case, tabs, or line breaks.
    posts["Content"] = posts["Content"].astype(object).str.replace(r" {2,}", " ", regex=True)
    encoded_posts = tokenizer.encode_batch(posts["Content"].tolist(), add_special_tokens=True)
    posts["RobertaTokenCount"] = pd.Series(
        [len(encoded.ids) for encoded in encoded_posts], index=posts.index, dtype="int32",
    )
    too_long = posts["RobertaTokenCount"] > 512
    return posts.loc[~too_long], int(too_long.sum())


def read_filtered_posts(history_file, users, tokenizer):
    """Input: Raw history file, eligible users, and the tokenizer backend.
    Output: Retained posts with user labels/confidence, plus overlength count.
    Steps: Filter manageable batches, combine retained rows, and join user annotations.
    """
    logger.print(f"read_filtered_posts: Reading {history_file} in batches and joining retained posts to user labels.")
    history = pq.ParquetFile(history_file)
    retained_batches = []
    overlength = 0

    # Read the large raw file in batches; keep only the filtered subset in memory.
    for batch in history.iter_batches(batch_size=32768):
        # Preserve nullable integer IDs exactly rather than converting them to floats.
        posts = batch.to_pandas(types_mapper=pd.ArrowDtype)
        retained, excluded = filter_posts(posts, users, tokenizer)
        if not retained.empty:
            retained_batches.append(retained)
        overlength += excluded

    if retained_batches:
        posts = pd.concat(retained_batches, ignore_index=True)
    else:
        # Preserve the columns even when no posts survive the filters.
        posts = history.schema_arrow.empty_table().to_pandas(types_mapper=pd.ArrowDtype)
        posts["RobertaTokenCount"] = pd.Series(dtype="int32")

    if posts["PostId"].duplicated().any():
        raise ValueError("Duplicate retained PostId")
    posts = posts.merge(users, on="UserId", how="inner", sort=False, validate="many_to_one")
    columns = history.schema_arrow.names + [
        "TrumpStance", "HarrisStance", "RobertaTokenCount", "TrumpConfidence", "HarrisConfidence",
    ]
    return posts[columns], overlength


def build_dataset(raw_dir=RAW, output_dir=COHORT):
    """Input: Raw-data and output directories; defaults listed in USAGE.
    Output: users.parquet, filtered_posts.parquet, and printed dataset statistics.
    Steps: Select users, filter their posts, save both tables, and print the counts.
    """
    logger.print(f"build_dataset: Building cohort from {raw_dir} into {output_dir}.")
    from transformers import AutoTokenizer

    users = select_users(raw_dir / "llm_annotated_full_user_stance_dataset.parquet")
    tokenizer = AutoTokenizer.from_pretrained("FacebookAI/roberta-base", use_fast=True)
    posts, overlength = read_filtered_posts(
        raw_dir / "user_post_history_dataset.parquet", users, tokenizer.backend_tokenizer,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.print(f"build_dataset: Writing {output_dir / 'users.parquet'}.")
    users.to_parquet(output_dir / "users.parquet", index=False, compression="zstd")
    logger.print(f"build_dataset: Writing {output_dir / 'filtered_posts.parquet'}.")
    posts.to_parquet(output_dir / "filtered_posts.parquet", index=False, compression="zstd")

    counts = posts.groupby("UserId").size()
    logger.print(f"Eligible users: {len(users):,}; users with posts: {len(counts):,}; posts: {len(posts):,}")
    if not counts.empty:
        logger.print(f"Posts per user: median {counts.median():g}, mean {counts.mean():.2f}")
    logger.print(f"Excluded {overlength} overlength matching posts.")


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
    build_dataset(Path(g_Arguments.get("raw_dir")), Path(g_Arguments.get("output_dir")))
    logger.print("main: Stage complete.")


if __name__ == "__main__":
    main()
