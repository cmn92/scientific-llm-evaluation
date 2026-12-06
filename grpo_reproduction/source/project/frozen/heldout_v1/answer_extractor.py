import re

from verifier import verify_scientific

def extract_final_answer(response):

    if not isinstance(response, str):
        return None

    response = response.strip()

    if not response:
        return None

    # Handle reasoning content appearing in the response.
    closing_tags = re.findall(
        r"</think>",
        response,
        flags=re.IGNORECASE
    )

    if len(closing_tags) > 1:
        return None

    if len(closing_tags) == 1:

        response = re.split(
            r"</think>",
            response,
            flags=re.IGNORECASE
        )[1].strip()

    # Reject unclosed or unexpected thinking tags.
    if re.search(r"</?think>", response, re.IGNORECASE):
        return None

    if not response:
        return None

    matches = re.findall(
        r"^[ \t]*FINAL_ANSWER:[ \t]*([^\r\n]+)$",
        response,
        flags=re.MULTILINE | re.IGNORECASE
    )

    if len(matches) != 1:
        return None

    final_answer = matches[0].strip()

    last_line = response.splitlines()[-1].strip()

    if not last_line.upper().startswith("FINAL_ANSWER:"):
        return None

    return final_answer if final_answer else None


def evaluate_response(response, problem):

    final_answer = extract_final_answer(response)

    if final_answer is None:
        return {
            "extracted_answer": None,
            "correct": False,
            "reward": 0.0,
            "format_error": True
        }

    correct = verify_scientific(
        final_answer,
        problem["answer"],
        problem["unit"],
        problem["tolerance"]
    )

    return {
        "extracted_answer": final_answer,
        "correct": correct,
        "reward": float(correct),
        "format_error": False
    }