import ollama

dataset = [
    {"question": "Sarah has 12 apples and gives away 5. How many remain?", "answer": "7"},
    {"question": "What is 8 multiplied by 6?", "answer": "48"},
    {"question": "A book costs 15 dollars. How much do 4 books cost?", "answer": "60"},
    {"question": "What is 144 divided by 12?", "answer": "12"},
    {"question": "What is 25 percent of 80?", "answer": "20"}
]

total_correct = 0
for data in dataset:
    question = data.get('question')
    expected_answer = data.get('answer')

    response = ollama.generate(
        model="gemma3:1b",
        prompt=question + "\nReturn only the numerical answer.",
        options={"temperature": 0}
    )

    model_answer = response.response.strip()

    correct = model_answer == expected_answer
    total_correct += int(correct)

    print("Question:", question)
    print("Expected answer:", expected_answer)
    print("Model answer:", model_answer)
    print("Correct:", correct)

print("Accuracy:", total_correct/(len(dataset)))
