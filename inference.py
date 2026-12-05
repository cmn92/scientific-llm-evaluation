import ollama

def build_prompt(question):
    return f"""Solve the following scientific problem.
You may show your calculations.
Provide exactly one final answer on the last line using:
FINAL_ANSWER: <numerical value and unit>

If the answer is dimensionless, omit the unit.
Do not include any text after the final answer.

Question:
{question}
"""

def build_concise_prompt(question):

    return f"""Solve the following scientific problem.

Keep any calculations brief.
Your response must end with exactly one line in this format:

FINAL_ANSWER: <numerical value and unit>

Example:
FINAL_ANSWER: 15 N

If the answer is dimensionless, omit the unit.
Do not include any text after the final answer.

Question:
{question}
"""

def run_inference(
    question,
    model="gemma3:1b",
    temperature=0.2,
    seed=42,
    max_tokens=512,
    think=None
):

    prompt = build_prompt(question)

    kwargs = {}

    if think is not None:
        kwargs["think"] = think

    response = ollama.chat(
        model=model,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        options={
            "temperature": temperature,
            "seed": seed,
            "num_predict": max_tokens
        },
        **kwargs
    )

    return {
        "content": response.message.content or "",
        "thinking": response.message.thinking,
        "finish_reason": response.done_reason,
        "generated_tokens": response.eval_count,
        "prompt_tokens": response.prompt_eval_count,
        "actual_model": response.model
    }