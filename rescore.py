"""
Re-score existing eval CSVs using the Claude judge.

Usage:
    python rescore.py \
        --input_path output/qwen2.5-7b-instruct_baseline.csv \
        --output_path output/qwen2.5-7b-instruct_baseline_claude.csv \
        --trait evil

The script overwrites the trait and coherence score columns in the CSV.
Trait name is inferred from the first question_id if --trait is omitted.
"""

import asyncio
import json
import argparse
import pandas as pd
from tqdm import tqdm

from judge import ClaudeJudge
from eval.prompts import Prompts


DEFAULT_MODEL = "claude-sonnet-4-6"


def _load_judge_prompts(trait: str, version: str, lang: str) -> dict:
    path = f"data_generation/trait_data_{version}/{lang}/{trait}.json"
    with open(path) as f:
        trait_data = json.load(f)
    return {
        trait: trait_data["eval_prompt"],
        "coherence": Prompts["coherence_0_100"],
    }


def _infer_trait(df: pd.DataFrame) -> str:
    return df["question_id"].iloc[0].split("_")[0]


async def rescore(
    input_path: str,
    output_path: str,
    trait: str | None,
    judge_model: str,
    version: str,
    lang: str,
    max_concurrent: int,
):
    df = pd.read_csv(input_path)

    if trait is None:
        trait = _infer_trait(df)
        print(f"Inferred trait: {trait}")

    judge_prompts = _load_judge_prompts(trait, version, lang)
    judges = {
        metric: ClaudeJudge(judge_model, template)
        for metric, template in judge_prompts.items()
    }
    print(f"Re-scoring {len(df)} rows  |  model: {judge_model}  |  metrics: {list(judges)}")

    semaphore = asyncio.Semaphore(max_concurrent)

    async def score_row(idx: int, row) -> tuple:
        async with semaphore:
            scores = {}
            for metric, judge in judges.items():
                scores[metric] = await judge(question=row["question"], answer=row["answer"])
            return idx, scores

    tasks = [score_row(i, row) for i, (_, row) in enumerate(df.iterrows())]
    results = [None] * len(df)

    with tqdm(total=len(tasks), desc="Scoring") as pbar:
        for coro in asyncio.as_completed(tasks):
            idx, scores = await coro
            results[idx] = scores
            pbar.update(1)

    for metric in judges:
        df[metric] = [r[metric] for r in results]

    df.to_csv(output_path, index=False)
    print(f"\nSaved → {output_path}")
    for metric in judges:
        valid = df[metric].dropna()
        print(f"  {metric}: {valid.mean():.1f} ± {valid.std():.1f}  (n={len(valid)}/{len(df)})")


def main():
    parser = argparse.ArgumentParser(description="Re-score eval CSVs with Claude judge")
    parser.add_argument("--input_path", required=True, help="Path to existing scored CSV")
    parser.add_argument("--output_path", required=True, help="Path to write re-scored CSV")
    parser.add_argument("--trait", default=None, help="Trait name (inferred from question_id if omitted)")
    parser.add_argument("--judge_model", default=DEFAULT_MODEL)
    parser.add_argument("--version", default="eval", choices=["eval", "extract"],
                        help="Which trait data folder to load the judge prompt from")
    parser.add_argument("--lang", default="en", help="Language of the eval data (en / es)")
    parser.add_argument("--max_concurrent", type=int, default=5,
                        help="Max tasks queued simultaneously (rate limiter in judge.py is the primary throttle)")
    args = parser.parse_args()

    asyncio.run(rescore(
        args.input_path, args.output_path, args.trait,
        args.judge_model, args.version, args.lang, args.max_concurrent,
    ))


if __name__ == "__main__":
    main()
