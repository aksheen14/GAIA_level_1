from dotenv import load_dotenv
import os
from agent import Avon
import requests
from langchain_core.messages import HumanMessage
import pandas as pd

load_dotenv()  
HF_TOKEN = os.getenv("HF_TOKEN")
DEFAULT_API_URL = "https://agents-course-unit4-scoring.hf.space"


def test1_avon():
    print("test script started")

    response = response.get(f"{DEFAULT_API_URL}/random-question", timeout=15)
    response.raise_for_status()
    item = response.json()

    task_id = item["task_id"]
    question_text = item["question"]
    file_name = item["file_name"]



    print(item)                     # look at it once to see all its keys
    print(task_id)
    print(question_text)
    print(file_name)    # empty if there's no attachment

    print("about to create Avon")
    agent = Avon()
    question = question + f" This question's task_id is: {task_id}."
    if file_name:
        question = question + f" This question has an attached file: {file_name}."
    initial_state = {"messages": [HumanMessage(content=question_text)]}
    result = agent.graph.invoke(initial_state, config={"recursion_limit": 15})


    # Print every message in result["messages"]: its type, .content and .tool_calls.
    print(f"Message type: {message.type}\nMessage content: {message.content}\nTool call: {message.tool_calls}" for message in result["message"])
    
