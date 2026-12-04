from dotenv import load_dotenv
from agent import Avon, extract_text
from langchain_core.messages import HumanMessage
import json

load_dotenv()  
DEFAULT_API_URL = "https://agents-course-unit4-scoring.hf.space"

with open("questions.json", encoding="utf-8") as f:
    QUESTIONS = {q["task_id"]: q for q in json.load(f)}   # look up a question by its task_id


TEST_CASES = {q["task_id"][:8]: q["task_id"] for q in QUESTIONS.values()}
TEST_CASES = {k: v for k, v in TEST_CASES.items()
    if k in {"7bd855d8", "4fc2f1ae", "3f57289b", "840bfca7", "a0c07678", "1f975693"}}

def run_one(item):
    
    print("test script started")

    task_id = item["task_id"]
    question_text = item["question"]
    file_name = item.get("file_name")
    
    try:
        print(item)                     # look at it once to see all its keys
        print(task_id)
        print(question_text)
        print(file_name)    # empty if there's no attachment

        print("about to create Avon")
        agent = Avon()
        question_text = agent.build_message(question_text, task_id, file_name)
        print("MESSAGE SENT TO MODEL:", question_text)

        initial_state = {"messages": [HumanMessage(content=question_text)]}
        for step in agent.graph.stream(initial_state, config={"recursion_limit": 30}, stream_mode="updates"):
            for node_name, update in step.items():
                for message in update["messages"]:
                    print(f"--- {node_name} | {message.type}")
                    print(str(message.content)[:500])
                    print("Tool calls:", getattr(message, "tool_calls", None))        
        last_ai_message = extract_text(update["messages"][-1].content).strip()
        
        print("FINAL ANSWER RETURNED:", last_ai_message)
    except Exception as e:
        print(f"Test case {task_id} failing because {type(e).__name__}: {e}")
        return f"ERROR: {type(e).__name__}: {e}"
    return last_ai_message


if __name__ == "__main__":
    output = {}
    for label, task_id in TEST_CASES.items():
        print(f"\n========== {label} ==========")
        output[label] = run_one(QUESTIONS[task_id])

    for label, answer in output.items():
        print(f"{label:18} -> {answer!r}")
    