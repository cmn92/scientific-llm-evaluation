def build_prompt(question):

    return (
        "Solve the following scientific problem.\n\n"
        "You may show your calculations.\n\n"
        "Provide exactly one final answer on the last line using:\n\n"
        "FINAL_ANSWER: <numerical value and unit>\n\n"
        "If the answer is dimensionless, omit the unit.\n\n"
        "Do not include any text after the final answer.\n\n"
        f"Question:\n{question}\n"
    )
