import json
import requests

DEFAULT_API_URL = "https://agents-course-unit4-scoring.hf.space"

response = requests.get(f"{DEFAULT_API_URL}/questions", timeout=15)
response.raise_for_status()
questions = response.json()

with open("questions.json", "w", encoding="utf-8") as f:
    json.dump(questions, f, indent=2, ensure_ascii=False)

for i, q in enumerate(questions):
    print(i, q["task_id"], q.get("file_name") or "-", q["question"][:80])