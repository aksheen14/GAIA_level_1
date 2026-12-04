from dotenv import load_dotenv
from agent import Avon, download_file
from langchain_core.messages import HumanMessage
import requests
load_dotenv()  
DEFAULT_API_URL = "https://agents-course-unit4-scoring.hf.space"


def test1_avon():
    print("test script started")

    # response = requests.get(f"{DEFAULT_API_URL}/random-question", timeout=15)
    # response.raise_for_status()
    # item = response.json()
    item = {"task_id": "f918266a-b3e0-4914-865d-4faa564f1aef",
        "question": "What is the final numeric output from the attached Python code?",
        "file_name": "f918266a-b3e0-4914-865d-4faa564f1aef.py"}

    task_id = item["task_id"]
    question_text = item["question"]
    file_name = item.get("file_name")



    print(item)                     # look at it once to see all its keys
    print(task_id)
    print(question_text)
    print(file_name)    # empty if there's no attachment

    print("about to create Avon")
    agent = Avon()
    question_text = agent.build_message(question_text, task_id, file_name)
    print("MESSAGE SENT TO MODEL:", question_text)

    initial_state = {"messages": [HumanMessage(content=question_text)]}
    for step in agent.graph.stream(initial_state, config={"recursion_limit": 15}, stream_mode="updates"):
        for node_name, update in step.items():
            for message in update["messages"]:
                print(f"--- {node_name} | {message.type}")
                print(str(message.content)[:500])
                print("Tool calls:", getattr(message, "tool_calls", None))
    answer = agent(item["question"], task_id, file_name)
    print("FINAL ANSWER RETURNED:", repr(answer))



def test_download():
    # item = {"task_id": "f918266a-b3e0-4914-865d-4faa564f1aef",
    #     "question": "What is the final numeric output from the attached Python code?",
    #     "file_name": "f918266a-b3e0-4914-865d-4faa564f1aef.py"}

    # task_id = item["task_id"]    
    r = requests.get(f"{DEFAULT_API_URL}/files/f918266a-b3e0-4914-865d-4faa564f1aef", timeout=15)
    print(r.status_code, r.text)
    print(f"testing download: {download_file(task_id)}")

if __name__ == "__main__":
    # test_download()
    test1_avon()