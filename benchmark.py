import json
import time
import argparse
from collections import defaultdict
from pathlib import Path

from inference import run_inference
from answer_extractor import evaluate_response
from verifier import verify_exact, verify_numeric
from api_inference import run_api_inference

parser = argparse.ArgumentParser(description='Scientific reasoning benchmark')
parser.add_argument('--model', default='gemma3:1b')
parser.add_argument('--temperature', type=float, default=0.2)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--run-id', type=int, default=1)
parser.add_argument('--limit', type=int, default=None)
parser.add_argument('--backend', choices=['ollama', 'openrouter'], default='ollama')
parser.add_argument('--max-tokens', type=int, default=512)
parser.add_argument('--think', choices=['default','on','off'],default='default')
parser.add_argument("--dataset", default="data/scientific_problems.json")
parser.add_argument("--output-dir", default="results")

args = parser.parse_args()

MODEL = args.model
TEMPERATURE = args.temperature
SEED = args.seed
RUN_ID = args.run_id
LIMIT = args.limit
BACKEND = args.backend
MAX_TOKENS = args.max_tokens
DATASET = Path(args.dataset)
OUTPUT_DIR = Path(args.output_dir)
THINK = {
    "default": None,
    "on": True,
    "off": False
}[args.think]

def load_dataset():
    with open(DATASET) as f:
        dataset = json.load(f)

    return dataset
    
def evaluate_problem(problem):

    start_time = time.perf_counter()

    if BACKEND == "ollama":

        local_result = run_inference(
            question=problem["question"],
            model=MODEL,
            temperature=TEMPERATURE,
            seed=SEED,
            max_tokens=MAX_TOKENS,
            think=THINK
        )

        response = local_result["content"]

        metadata = {
            "thinking": local_result["thinking"],
            "finish_reason": local_result["finish_reason"],
            "generated_tokens": local_result["generated_tokens"],
            "prompt_tokens": local_result["prompt_tokens"],
            "actual_model": local_result["actual_model"],
            "think": THINK
        }

    elif BACKEND == "openrouter":

        api_result = run_api_inference(
            question=problem["question"],
            model=MODEL,
            temperature=TEMPERATURE,
            seed=SEED,
            max_tokens=MAX_TOKENS
        )

        response = api_result["content"]

        metadata = {
            "finish_reason": api_result["finish_reason"],
            "usage": api_result["usage"],
            "actual_model": api_result["model"],
            "provider": api_result["provider"],
            "response_id": api_result["response_id"],
            "request_settings": api_result["request_settings"]
        }

    else:
        raise ValueError(f"Unknown backend: {BACKEND}")


    inference_time = time.perf_counter() - start_time

    evaluation = evaluate_response(
        response,
        problem
    )

    extracted = evaluation["extracted_answer"]

    exact_correct = False
    numeric_correct = False

    if extracted is not None:

        exact_correct = verify_exact(
            extracted,
            problem["answer"]
        )

        numeric_correct = verify_numeric(
            extracted,
            problem["answer"],
            problem["tolerance"]
        )

    return {
        "problem_id": problem["id"],
        "category": problem["category"],
        "topic": problem["topic"],
        "difficulty": problem["difficulty"],
        "question": problem["question"],
        "expected_answer": problem["answer"],
        "expected_unit": problem["unit"],
        "tolerance": problem["tolerance"],
        "model": MODEL,
        "backend": BACKEND,
        "max_tokens": MAX_TOKENS,
        "run_id": RUN_ID,
        "seed": SEED,
        "temperature": TEMPERATURE,
        "raw_response": response,
        "extracted_answer": extracted,
        "v1_correct": exact_correct,
        "v2_correct": numeric_correct,
        "v3_correct": evaluation["correct"],
        "reward": evaluation["reward"],
        "format_error": evaluation["format_error"],
        "inference_time_seconds": inference_time,
        "metadata": metadata
    }

def main():

    dataset = load_dataset()

    if LIMIT is not None:
        dataset = dataset[:LIMIT]

    output_dir = OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    safe_model_name = MODEL.replace(":", "_").replace("/", "_")

    final_path = output_dir / (
        f"{safe_model_name}_run_{RUN_ID}.json"
    )

    checkpoint_path = final_path.with_suffix(".partial")
    temp_path = final_path.with_suffix(".tmp")

    # Avoid repeating completed experiments.
    if final_path.exists():
        print(f"Run already completed: {final_path}")
        return

    # Resume an interrupted experiment.
    if checkpoint_path.exists():

        with open(checkpoint_path) as file:
            results = json.load(file)

        expected_ids = [
            p["id"] for p in dataset[:len(results)]
        ]

        saved_ids = [
            r["problem_id"] for r in results
        ]

        if saved_ids != expected_ids:
            raise ValueError("Checkpoint dataset mismatch")

        for r in results:
            if (
                r["model"] != MODEL
                or r["seed"] != SEED
                or r["temperature"] != TEMPERATURE
                or r["max_tokens"] != MAX_TOKENS
                or r["backend"] != BACKEND
            ):
                raise ValueError(
                    "Checkpoint configuration mismatch"
                )

        print(
            f"Resuming from {len(results)}/{len(dataset)}"
        )

    else:
        results = []

    for index in range(len(results), len(dataset)):

        problem = dataset[index]

        try:
            result = evaluate_problem(problem)

        except Exception as error:

            print(f"\nInference failed: {error}")
            print(f"Completed questions: {len(results)}")
            print("Rerun the same command to resume.")
            raise

        results.append(result)

        # Save safely after every completed response.
        with open(temp_path, "w") as file:
            json.dump(results, file, indent=4)

        temp_path.replace(checkpoint_path)

        status = (
            "CORRECT"
            if result["v3_correct"]
            else "INCORRECT"
        )

        print(
            f"[{index + 1}/{len(dataset)}] "
            f"{problem['id']} | "
            f"{status} | "
            f"Answer: {result['extracted_answer']} | "
            f"Expected: {problem['answer']} | "
            f"Time: {result['inference_time_seconds']:.2f}s",
            flush=True
        )

    # Mark the experiment as completed.
    checkpoint_path.replace(final_path)

    print(f"\nResults saved to {final_path}")

    summarize_results(results)


def save_results(results):

    Path("results").mkdir(exist_ok=True)

    safe_model_name = MODEL.replace(":", "_").replace("/", "_")

    filename = (
        f"results/{safe_model_name}_"
        f"run_{RUN_ID}.json"
    )

    if Path(filename).exists():
        raise FileExistsError(
            f'Results file already exists: {filename}'
        )
    
    with open(filename, "w") as file:
        json.dump(results, file, indent=4)

    print(f"\nResults saved to {filename}")


def summarize_results(results):

    total = len(results)

    print("\nBENCHMARK SUMMARY")
    print("-" * 40)
    print(f"Model: {MODEL}")
    print(f"Questions: {total}")

    for version in ["v1_correct", "v2_correct", "v3_correct"]:

        correct = sum(r[version] for r in results)

        accuracy = correct / total

        print(f"{version}: {correct}/{total} ({accuracy:.2%})")

    format_errors = sum(
        r["format_error"] for r in results
    )

    print(f"Format errors: {format_errors}")

    average_time = sum(
        r["inference_time_seconds"] for r in results
    ) / total

    print(f"Average inference time: {average_time:.2f}s")

    categories = defaultdict(list)

    for result in results:
        categories[result["category"]].append(result)

    print("\nACCURACY BY CATEGORY")

    for category, records in categories.items():

        correct = sum(
            r["v3_correct"] for r in records
        )

        accuracy = correct / len(records)

        print(
            f"{category}: "
            f"{correct}/{len(records)} "
            f"({accuracy:.2%})"
        )


if __name__ == "__main__":
    main()