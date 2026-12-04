from dotenv import load_dotenv
from agent import Avon, extract_text
from langchain_core.messages import HumanMessage
import json

load_dotenv()  
DEFAULT_API_URL = "https://agents-course-unit4-scoring.hf.space"

# TEST_CASES = {
#     # "python_file":      "f918266a-b3e0-4914-865d-4faa564f1aef",  # #11 .py file (already passing)
#     # "excel":            "7bd855d8-463d-4ed5-93ca-5fe35145f733",  # #18 .xlsx: download, then pandas
#     # "python_reasoning": "6f37996b-2ac7-44b0-8e68-6d28256631b4",  # #5 operation table: model should write Python
#     # "wikipedia":        "8e867cd7-cff9-4e6c-867a-ff5ddc2550be",  # #0 Mercedes Sosa: summary vs full article
#     # "search_and_read":  "305ac316-eef6-4446-960a-92d80d542f82",  # #10 Polish actor: search, then page, "first name only"
#     # "list_format":      "3cef3a44-215e-4aed-8e3b-b1e3f08063b7",  # #8 grocery list: alphabetised, comma-separated
#     "audio":     "99c9cc74-fdc8-46c6-8f8d-3ce2d3bfeea3",  # strawberry pie .mp3 (transcript)
#     "audio_2":   "1f975693-876d-457b-a649-393859e79bf3",  # calculus pages .mp3
#     "youtube":   "9d191bce-651d-4746-be2d-7ef8ecadb9c2",  # Teal'c: spoken answer
#     # "image":   "cca530fc-4052-43b2-b130-b30968d8aa44",  # chess position .png   
# }

with open("questions.json", encoding="utf-8") as f:
    QUESTIONS = {q["task_id"]: q for q in json.load(f)}   # look up a question by its task_id


TEST_CASES = {q["task_id"][:8]: q["task_id"] for q in QUESTIONS.values()}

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
    # output = {}
    # for label, task_id in TEST_CASES.items():
    #     print(f"\n========== {label} ==========")
    #     output[label] = run_one(QUESTIONS[task_id])

    # for label, answer in output.items():
    #     print(f"{label:18} -> {answer!r}")
    
    q = {x["task_id"]: x for x in json.load(open("questions.json"))}["a0c07678-e491-4bbc-8f0b-07405144218f"]
    print(repr(Avon()(q["question"], q["task_id"], q.get("file_name", ""))))