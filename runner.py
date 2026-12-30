
import json
import os
import ollama
import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------
# EXPERIMENT CONFIGURATION
# --------------------------------

MODELS = [
    "llama3.2:1b",
    "qwen2.5:0.5b"
]

RUNS_PER_CONFIG = 3

PARAM_GRID = [
    {"temperature": 0.0, "top_k": 10, "top_p": 0.5},
    {"temperature": 0.3, "top_k": 40, "top_p": 0.9},
    {"temperature": 0.8, "top_k": 40, "top_p": 0.9},
    {"temperature": 1.2, "top_k": 100, "top_p": 1.0},
]


# --------------------------------
# LEXICAL DIVERSITY
# --------------------------------

def calculate_diversity(responses):

    valid_responses = [
        response.strip()
        for response in responses
        if response and response.strip()
    ]

    if len(valid_responses) < 2:
        return 0.0

    try:

        vectorizer = TfidfVectorizer()
        vectors = vectorizer.fit_transform(valid_responses)

        similarity_matrix = cosine_similarity(vectors)

        np.fill_diagonal(similarity_matrix, np.nan)

        diversity = 1.0 - np.nanmean(similarity_matrix)

        return float(diversity)

    except ValueError:

        return 0.0


# --------------------------------
# RESPONSE LENGTH
# --------------------------------

def calculate_average_length(responses):

    valid_responses = [
        response.strip()
        for response in responses
        if response and response.strip()
    ]

    if not valid_responses:
        return 0.0

    word_counts = [
        len(response.split())
        for response in valid_responses
    ]

    return round(float(np.mean(word_counts)), 2)


# --------------------------------
# DETERMINISM CHECK
# --------------------------------

def check_determinism(responses):

    valid_responses = [
        response.strip()
        for response in responses
        if response and response.strip()
    ]

    if not valid_responses:
        return False

    return len(set(valid_responses)) == 1


# --------------------------------
# RUN EXPERIMENTS
# --------------------------------

def run_experiments():

    if not os.path.exists("benchmark_prompts.json"):

        print("[X] Error: benchmark_prompts.json not found!")
        return

    with open("benchmark_prompts.json", "r", encoding="utf-8") as file:

        benchmarks = json.load(file)

    results = []

    total_experiments = (
        len(MODELS)
        * len(benchmarks)
        * len(PARAM_GRID)
    )

    completed_experiments = 0

    print("\n====================================")
    print("   LLM SAMPLING ANALYSIS STARTED")
    print("====================================")

    for model in MODELS:

        print(f"\n[+] Testing Model: {model}")

        for item in benchmarks:

            category = item["category"]
            prompt = item["prompt"]

            for config in PARAM_GRID:

                responses = []

                successful_runs = 0
                failed_runs = 0

                print(
                    f"\n -> Category: {category} | "
                    f"Temperature: {config['temperature']} | "
                    f"Top-K: {config['top_k']} | "
                    f"Top-P: {config['top_p']}"
                )

                # Generate multiple responses

                for run_number in range(1, RUNS_PER_CONFIG + 1):

                    try:

                        response = ollama.generate(
                            model=model,
                            prompt=prompt,
                            options={
                                "temperature": config["temperature"],
                                "top_k": config["top_k"],
                                "top_p": config["top_p"]
                            }
                        )

                        generated_text = response["response"].strip()

                        if generated_text:

                            responses.append(generated_text)
                            successful_runs += 1

                        else:

                            responses.append("")
                            failed_runs += 1

                    except Exception as error:

                        print(
                            f"   [X] Run {run_number} failed: {error}"
                        )

                        responses.append("")
                        failed_runs += 1

                # Calculate evaluation metrics

                diversity_score = calculate_diversity(responses)

                average_length = calculate_average_length(responses)

                deterministic = check_determinism(responses)

                completed_experiments += 1

                print(
                    f"   Successful Runs: {successful_runs} | "
                    f"Failed Runs: {failed_runs} | "
                    f"Diversity: {diversity_score:.4f}"
                )

                # Save experiment result

                results.append({

                    "model": model,

                    "category": category,

                    "prompt": prompt,

                    "temperature": config["temperature"],

                    "top_k": config["top_k"],

                    "top_p": config["top_p"],

                    "total_runs": RUNS_PER_CONFIG,

                    "successful_runs": successful_runs,

                    "failed_runs": failed_runs,

                    "average_response_length": average_length,

                    "runs_output": " || ".join(responses),

                    "lexical_diversity": diversity_score,

                    "is_deterministic": deterministic

                })

                print(
                    f"   Progress: {completed_experiments}/"
                    f"{total_experiments}"
                )

    # --------------------------------
    # SAVE RESULTS
    # --------------------------------

    df = pd.DataFrame(results)

    df.to_csv(
        "experiment_results.csv",
        index=False,
        encoding="utf-8"
    )

    print("\n====================================")
    print("       EXPERIMENTS COMPLETED")
    print("====================================")

    print(f"Total Experiment Configurations: {len(results)}")

    print(f"Total Successful Runs: {df['successful_runs'].sum()}")

    print(f"Total Failed Runs: {df['failed_runs'].sum()}")

    print("\nResults saved to experiment_results.csv")


# --------------------------------
# MAIN
# --------------------------------

if __name__ == "__main__":

    run_experiments()
