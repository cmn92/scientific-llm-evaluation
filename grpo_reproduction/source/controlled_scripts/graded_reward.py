import math

def graded_scientific_reward(response, problem):

    strict = evaluate_reward(
        response,
        problem,
        evaluate_response
    )

    # Preserve the existing strict reward.
    if strict["reward"] == 1.0:
        return 1.0

    # Never reward malformed responses.
    if strict["format_error"]:
        return 0.0

    if strict["extracted_answer"] is None:
        return 0.0

    reference = float(problem["answer"])

    if not math.isfinite(reference):
        return 0.0

    # Relative error is undefined for a zero reference.
    # Retain the strict reward in these cases.
    if reference == 0:
        return 0.0

    original_tolerance = float(
        problem["tolerance"]
    )

    thresholds = [
        (0.01, 0.50),
        (0.05, 0.25),
        (0.10, 0.10)
    ]

    for relative_tolerance, reward in thresholds:

        relaxed_problem = dict(problem)

        relaxed_problem["tolerance"] = max(
            original_tolerance,
            abs(reference) * relative_tolerance
        )

        result = evaluate_reward(
            response,
            relaxed_problem,
            evaluate_response
        )

        if result["reward"] == 1.0:
            return reward

    return 0.0


print("Graded scientific reward initialized.")