from typing import Annotated, TypedDict
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.tools.wikipedia.tool import WikipediaQueryRun
from langchain_community.utilities.wikipedia import WikipediaAPIWrapper

import subprocess
import sys
#from dotenv import load_dotenv
#import os
#load_dotenv()  
#HF_TOKEN = os.getenv("HF_TOKEN")


# --- 1. Agent State ---
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


# --- 2. Tools ---

search = DuckDuckGoSearchRun()
@tool
def search_tool(query: str) -> str:
    """Search the web using DuckDuckGo for up-to-date information."""
    try: 
        result = search.invoke(query)
    except Exception as e:
        result = f"DuckDuckGO search tool keeps failing because {e}"
    return result

@tool
def python_tool(code: str) -> str:
    """
    Performs written code for maths, counting, simulations, 
    text and string manipulation, and analysing files with pandas 
    and returns a deterministic answer. 
    
    IMPORTANT: You MUST print the final calculated value.
    Example: 
    'import math
    def f(x):
        return math.sqrt(x)
    print(f(16))'

    Arg:
        code: Valid Python code that prints the final answer.
    """

    try:
        completed = subprocess.run(
            [sys.executable, "-c", code],  # run this code with the same Python that's running your agent
            capture_output=True,           # collect what it prints (stdout) and its errors (stderr)
            text=True,                     # get strings back instead of bytes
            timeout=10,                    # stop after 10 seconds
        )
        if completed.returncode == 0:
            if completed.stdout:
                return completed.stdout
            else:
                return "No output. Did you forget to print() the answer?"
        else:
            return completed.stderr
        
    except subprocess.TimeoutExpired:
        return "Error: code timed out after 10 seconds"

@tool
def wikipedia_tool(query: str) -> str:
    """Search wikipedia for established entities and concepts. 
    Best for historical events, biographies, scientific principles, 
    geography, and well-known organizations where a single, 
    canonical overview is sufficient..
    
    
    Argt: 
        query: A structured query.
    
    """
    api_wrapper = WikipediaAPIWrapper(
        top_k_results=2,
        doc_content_chars_max=2000,
    )
    wiki_tool = WikipediaQueryRun(api_wrapper=api_wrapper)
    try: 
        result = wiki_tool.invoke(query)
        return result
    except Exception as e:
        return f"Wikipedia search tool keeps failing because {e}"





# @tool
# def fetch_a_web_page_tool(query: str) -> str:
#     """____"""
#     try: 
#         result = search.invoke(query)
#     except Exception as e:
#         result = f"fetch a_web_page_tool keeps failing because {e}"
#     return result

# @tool
# def download_tool(query: str) -> str:
#     """____"""
#     try: 
#         result = search.invoke(query)
#     except Exception as e:
#         result = f"fetch a_web_page_tool keeps failing because {e}"
#     return result

# @tool
# def vision_model_tool(query: str) -> str:
#     """____"""
#     try: 
#         result = search.invoke(query)
#     except Exception as e:
#         result = f"fetch a_web_page_tool keeps failing because {e}"
#     return result

# @tool
# def speech_to_text_tool(query: str) -> str:
#     """____"""
#     try: 
#         result = search.invoke(query)
#     except Exception as e:
#         result = f"fetch a_web_page_tool keeps failing because {e}"
#     return result


# @tool
# def youtube_transcription_tool(query: str) -> str:
#     """____"""
#     try: 
#         result = search.invoke(query)
#     except Exception as e:
#         result = f"fetch a_web_page_tool keeps failing because {e}"
#     return result

tools = [search_tool, python_tool, wikipedia_tool]


# --- 3. LLM Setup ---
llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-72B-Instruct",  # example model
    task="text-generation",
)
chat = ChatHuggingFace(llm=llm, verbose=True)
chat_with_tools = chat.bind_tools(tools)


# --- 4. Nodes ---
def assistant(state: AgentState):
    sys_msg = SystemMessage(
        content=(
            "You are a helpful assistant. Use the provided tools when needed, "
            "and return a concise, direct final answer."
        )
    )
    response = chat_with_tools.invoke([sys_msg] + state["messages"])
    return {"messages": [response]}



# --- 5. Avon Class (imported by app.py) ---
class Avon:
    def __init__(self):
        builder = StateGraph(AgentState)

        builder.add_node("assistant", assistant)
        builder.add_node("tools", ToolNode(tools))

        builder.add_edge(START, "assistant")
        builder.add_conditional_edges("assistant", tools_condition)
        builder.add_edge("tools", "assistant")

        self.graph = builder.compile()
        print("Avon initialized.")

    def __call__(self, question: str) -> str:
        print(f"Avon has received question (first 50 chars): {question[:50]}...")
        initial_state = {"messages": [HumanMessage(content=question)]}
        result = self.graph.invoke(initial_state)
        final_answer = result["messages"][-1].content

        print(f"Avon is returning an answer: {final_answer}")
        return final_answer