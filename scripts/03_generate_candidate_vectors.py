"""Stage 3: extract candidate vectors and average each candidate per user.

USAGE:
    .venv/bin/python scripts/03_generate_candidate_vectors.py [name=value ...]

Inputs/defaults (relative to the repository):
    posts=         data/processed/high_confidence_cohort/filtered_posts.parquet
    vector_dir=    data/vectors/high_confidence_cohort
    baseline_dir=  data/vectors/baselines/isolated_names
    device=        omitted (CUDA when available, otherwise CPU); specify cpu or cuda

    log_level=    20 (INFO); 10 enables per-post DEBUG logging

Writes user_candidate_vectors.parquet and candidate_baselines.npz.
Assumes stage 2 has already filtered users/posts, normalized text, and removed
oversized inputs and duplicate posts. Rerunning replaces the saved outputs.
"""
from pathlib import Path
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lib.ArgumentParser import ArgumentParser
from lib.Logger import Logger
from lib.roberta_mentions import RobertaMentionExtractor

POSTS = ROOT / "data/processed/high_confidence_cohort/filtered_posts.parquet"
VECTORS = ROOT / "data/vectors/high_confidence_cohort"
BASELINES = ROOT / "data/vectors/baselines/isolated_names"


# All inputs have defaults; no command-line arguments are required.
REQUIRED_ARGUMENTS = []
OPTIONAL_ARGUMENTS = {
    "posts": POSTS,
    "vector_dir": VECTORS,
    "baseline_dir": BASELINES,
    "device": None,
    "log_level": 20,  # 10=DEBUG, 20=INFO, 30=WARNING
}
g_Arguments = ArgumentParser()
logger = Logger(Path(__file__).stem)


def extract_baselines(extractor):
    """Input: The loaded RoBERTa extractor.
    Output: A dictionary containing the isolated Trump and Harris vectors.
    Steps: Encode the two names, each with its established leading space.
    """
    logger.print("extract_baselines: Encoding isolated Trump and Harris names.")
    trump_result, harris_result = extractor([" Trump", " Harris"])
    return {
        "Trump": trump_result["Trump"][0].numpy(),
        "Harris": harris_result["Harris"][0].numpy(),
    }


def add_post_vectors(user_vectors, post, mentions):
    """Input: Running user totals, one post, and its extracted candidate vectors.
    Output: Updated totals in user_vectors; nothing returned.
    Steps: Create each user's candidate record, add occurrences, and count the post.
    """
    logger.print(f"add_post_vectors: Adding candidate occurrences for user {post['UserId']}.", level=10)
    for candidate, vectors in mentions.items():
        if not vectors:
            continue

        key = (post["UserId"], candidate)
        if key not in user_vectors:
            user_vectors[key] = {
                "UserId": post["UserId"],
                "TargetEntity": candidate,
                "StanceLabel": post[candidate + "Stance"],
                "ConfidenceLevel": post[candidate + "Confidence"],
                "VectorSum": np.zeros(768, dtype=np.float64),
                "MentionCount": 0,
                "PostCount": 0,
            }

        user = user_vectors[key]
        # Repeated names in the same post each contribute to the average.
        for vector in vectors:
            user["VectorSum"] += vector.numpy()
            user["MentionCount"] += 1
        user["PostCount"] += 1


def average_user_vectors(posts_path, extractor):
    """Input: Stage-2 post file and the loaded RoBERTa extractor.
    Output: One record per user/candidate, with mean vector, counts, and label.
    Steps: Read posts, encode small batches, collect totals, and divide by counts.
    """
    logger.print(f"average_user_vectors: Reading {posts_path} and averaging candidate occurrences per user.")
    user_vectors = {}
    processed = 0
    started = time.monotonic()

    for batch in pq.ParquetFile(posts_path).iter_batches(batch_size=8192):
        # Similar-length posts need less padding when encoded together.
        posts = sorted(batch.to_pylist(), key=lambda post: post["RobertaTokenCount"])
        for start in range(0, len(posts), 64):
            post_batch = posts[start:start + 64]
            texts = [post["Content"] for post in post_batch]
            extracted = extractor(texts)
            for post, mentions in zip(post_batch, extracted):
                add_post_vectors(user_vectors, post, mentions)

        processed += len(posts)
        logger.print(f"Processed {processed:,} posts in {time.monotonic() - started:.1f}s", level=10)

    records = []
    for key in sorted(user_vectors):
        user = user_vectors[key]
        mean_vector = user["VectorSum"] / user["MentionCount"]
        records.append({
            "UserId": user["UserId"],
            "TargetEntity": user["TargetEntity"],
            "StanceLabel": user["StanceLabel"],
            "StanceValue": 1 if user["StanceLabel"] == "Favor" else -1,
            "MentionCount": user["MentionCount"],
            "PostCount": user["PostCount"],
            "MeanVector": mean_vector.tolist(),
            "ConfidenceLevel": user["ConfidenceLevel"],
        })
    return records


def save_vectors(rows, baselines, vector_dir, baseline_dir):
    """Input: User means, baseline vectors, and their output directories.
    Output: The two saved vector files.
    Steps: Create directories, write typed user records, and save baselines.
    """
    logger.print("save_vectors: Saving user means and isolated-name baselines.")
    # Keep integer counts and a fixed 768-value vector in the saved file.
    schema = pa.schema([
        ("UserId", pa.int64()), ("TargetEntity", pa.string()), ("StanceLabel", pa.string()),
        ("StanceValue", pa.int8()), ("MentionCount", pa.int64()), ("PostCount", pa.int64()),
        ("MeanVector", pa.list_(pa.float64(), 768)), ("ConfidenceLevel", pa.float64()),
    ])
    vector_dir.mkdir(parents=True, exist_ok=True)
    baseline_dir.mkdir(parents=True, exist_ok=True)
    partial = vector_dir / "user_candidate_vectors.parquet.partial"
    logger.print(f"save_vectors: Writing {partial}, then moving to {vector_dir / 'user_candidate_vectors.parquet'}.")
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), partial, compression="zstd")
    partial.replace(vector_dir / "user_candidate_vectors.parquet")
    logger.print(f"save_vectors: Writing {baseline_dir / 'candidate_baselines.npz'}.")
    np.savez(baseline_dir / "candidate_baselines.npz", **baselines)


def generate_vectors(posts_path=POSTS, vector_dir=VECTORS, baseline_dir=BASELINES, device=None):
    """Input: Post path, output directories, and optional device; defaults above.
    Output: Saved baselines and per-user candidate means.
    Steps: Load RoBERTa once, extract baselines, aggregate posts, and save.
    """
    logger.print("generate_vectors: Loading frozen RoBERTa and generating candidate vectors.")
    extractor = RobertaMentionExtractor(device=device)
    baselines = extract_baselines(extractor)
    rows = average_user_vectors(posts_path, extractor)
    save_vectors(rows, baselines, vector_dir, baseline_dir)
    logger.print(f"Saved {len(rows):,} user-candidate means and both isolated-name baselines.")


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
    generate_vectors(Path(g_Arguments.get("posts")), Path(g_Arguments.get("vector_dir")),
                     Path(g_Arguments.get("baseline_dir")), g_Arguments.get("device"))
    logger.print("main: Stage complete.")


if __name__ == "__main__":
    main()
