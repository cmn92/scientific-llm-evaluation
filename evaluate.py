import ollama

question = "Sarah has 12 apples and gives away 5. How many apples does she have left?"

expected_answer = "7"

response = ollama.generate(
    model="gemma3:1b",
    prompt=question + "\nReturn only the numerical answer.",
    options={"temperature": 0}
)

model_answer = response.response.strip()

correct = model_answer == expected_answer

print("Question:", question)
print("Expected answer:", expected_answer)
print("Model answer:", model_answer)
print("Correct:", correct)