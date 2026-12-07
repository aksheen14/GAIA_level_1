from typing import Annotated, TypedDict
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, AIMessage
from langchain_core.tools import tool
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchResults
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.errors import GraphRecursionError  
from langfuse.langchain import CallbackHandler  
from langfuse import get_client  
import requests
import subprocess
import sys
from bs4 import BeautifulSoup
from pathlib import Path
import re
import tempfile
from dotenv import load_dotenv
import os
from huggingface_hub import hf_hub_download
import wikipedia
from urllib.parse import quote
import base64, mimetypes



DEFAULT_API_URL = "https://agents-course-unit4-scoring.hf.space"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; my-agent/1.0)"}
GAIA_REPO_ID = "gaia-benchmark/GAIA"
GAIA_FILES_FOLDER = "2023/validation"

# --- File-type instructions for attached files ---
FILE_INSTRUCTIONS = {
    ".py": 'Run it with python_tool using this code: import runpy; runpy.run_path(r"{path}", run_name="__main__")',
    ".xlsx": 'Open it with python_tool using pandas: import pandas as pd; df = pd.read_excel(r"{path}"); print(df). '
    'Each python_tool call starts fresh, so load the file again in every call.',
    ".xls": 'Open it with python_tool using pandas: import pandas as pd; df = pd.read_excel(r"{path}"); print(df). '
    'Each python_tool call starts fresh, so load the file again in every call.',
    ".csv": 'Open it with python_tool using pandas: import pandas as pd; df = pd.read_csv(r"{path}"); print(df). '
    'Each python_tool call starts fresh, so load the file again in every call.',
    ".txt": 'Read it with python_tool: print(open(r"{path}", encoding="utf-8").read())',
    ".json": 'Read it with python_tool: print(open(r"{path}", encoding="utf-8").read())',
    ".mp3": 'Use media_tool with path=r"{path}" and question="Transcribe this recording word for word, including everything that is said." Then answer from the transcript.',
    ".png": 'Use media_tool with path=r"{path}" and a question asking for exactly what you need from the image.',
    ".jpg": 'Use media_tool with path=r"{path}" and a question asking for exactly what you need from the image.',
}

NO_TOOL_YET = (
    "There is no tool for {suffix} files yet, so you cannot open this file. "
    "Answer as best you can from the question alone."
)

def file_instructions(path: str) -> str:
    """Return the instruction text for opening a downloaded file, based on its extension."""
    suffix = Path(path).suffix.lower()
    template = FILE_INSTRUCTIONS.get(suffix, NO_TOOL_YET)
    return template.format(path=path, suffix=suffix or "this type of")


load_dotenv()  
HF_TOKEN = os.getenv("HF_TOKEN")


# --- 1. Agent State ---
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


# --- 2. Tools ---
api_wrapper=DuckDuckGoSearchAPIWrapper(region="us-en")
search_results = DuckDuckGoSearchResults(
    max_results=3,
    output_format="list",
    api_wrapper=api_wrapper
)

SEARCH_LIMIT = 6
_search_count = 0      # reset at the start of every question

@tool
def search_tool(query: str) -> list | str:
    """Search the web using DuckDuckGo for up-to-date information.
        
        Arg: 
            query: A structured query
            
        Returns: Each result's title, snippet and link in a list"""
    
    global _search_count
    _search_count += 1
    if _search_count > SEARCH_LIMIT:
        return (
            f"search_tool is now disabled for this question ({SEARCH_LIMIT} searches used). "
            "Calling it again will return this same message. "
            "Open the most relevant page from your earlier results with web_page_tool or wikipedia_tool, "
            "or give your best answer now."
        )
    try: 
        results = search_results.invoke(query)
    except Exception as e:
        if "No results" in str(e):
            return "No results for this query. Try fewer or different words."
        return f"DuckDuckGO search tool keeps failing because {e}"

    results = [
        r for r in results
        if not _is_leak(r.get("link", ""), r.get("title", "") + " " + r.get("snippet", ""))
    ]
    if not results:
        return "No usable results for this query. Try fewer or different words."
    return results

@tool
def python_tool(code: str) -> str:
    """
    Performs written code for maths, counting, simulations, 
    text and string manipulation, and analysing files with pandas 
    and returns a deterministic answer. Each call runs in a fresh 
    process: nothing is kept between calls, so always include imports 
    and reload any files.
    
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
            timeout=30,                    # stop after 30 seconds
        )
        if completed.returncode == 0:
            if completed.stdout:
                return completed.stdout.strip()
            else:
                return "No output. Did you forget to print() the answer?"
        else:
            error = f"completed.stdout: {completed.stdout}, completed.stderr: {completed.stderr}"
            if "NameError" in completed.stderr:
                error += (
                    "\nNote: each python_tool call runs in a new process, so variables and imports "
                    "from earlier calls do not exist. Include all imports, file loading and "
                    "definitions in this call."
                )
            return error
    except subprocess.TimeoutExpired:
        return "Error: code timed out after 30 seconds"

def _page_text(url: str) -> str:
    """Fetch a web page and return all of its readable text. Raises on any problem."""
    response = requests.get(url, headers=HEADERS, timeout=15)
    response.raise_for_status()                      # 404 / 500 → raises HTTPError

    response.encoding = response.apparent_encoding
    content_type = response.headers.get("Content-Type", "")
    if "text/html" not in content_type:
        raise ValueError(f"this URL is {content_type or 'an unknown type'}, not a web page")

    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup.select("sup.reference, span.mw-editsection"):
        tag.decompose()
    for tag in soup.find_all(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


@tool
def web_page_tool(URL: str) -> str:
    """Reads full text of a page at a link. 
        Links are in the list returned by search_tool.
        Best results are returned when search_tool is used first.
        
        Args:
            URL: the full page address starting with https://
    
        Output: 
            str: text
    """
    try:
        if _is_leak(URL):
            return "Error: this page can't be opened. Use a different source."
        clean = _page_text(URL)
    except requests.exceptions.Timeout:
        return "Error: the page took longer than 15 seconds to load."
    except requests.exceptions.HTTPError as e:
        return f"Error: the server returned status {e.response.status_code}."
    except requests.exceptions.RequestException as e:
        return f"Error: could not fetch the page ({type(e).__name__}: {e})."
    except ValueError as e:                          # raised by our own content-type check
        return f"Error: {e}"

    original_length = len(clean)
    if original_length > 8000:
        clean = clean[:8000] + f"\nCut down from {original_length} to 8000 chars"
    
    return clean

BLOCKED_DOMAINS = ("huggingface.co", "github.com")
LEAK_PHRASES = ("gaia benchmark", "gaia-benchmark", "gaia dataset", "gaia validation", "agents course")

def _is_leak(link: str, text: str = "") -> bool:
    """True if a result probably comes from a copy or discussion of the GAIA benchmark."""
    link = link.lower()
    text = text.lower()
    if any(domain in link for domain in BLOCKED_DOMAINS):
        return True
    return any(phrase in link or phrase in text for phrase in LEAK_PHRASES)

@tool
def wikipedia_tool(query: str, keyword: str = "") -> str:
    """Read an English Wikipedia article, including its lists and tables.

    Finds the article that best matches `query`. Use `keyword` to jump to the part
    you need, such as a section name ("Discography", "Career", "Filmography") or a
    word you expect near the answer. Without a keyword, returns the start of the article.

    Args:
        query: the article topic, e.g. "Mercedes Sosa".
        keyword: optional word or section name to look for inside the article.
    """
    try:
        titles = wikipedia.search(query, results=1)
        if not titles:
            return f"No Wikipedia article found for '{query}'."
        title = titles[0]
        url = "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"))
        text = _page_text(url)
    except Exception as e:
        return f"Error: could not read the Wikipedia article ({type(e).__name__}: {e})"

    header = f"Article: {title}\nURL: {url}\n\n"
    if keyword:
        return header + keyword_windows(text, keyword)
    else:
        return header + text[:8000] + "\n\n[This is only the beginning of the article. To read a specific part, call wikipedia_tool again with the same query and keyword set to a section name, e.g. 'Discography', 'Career' or 'Filmography'.]"

def keyword_windows(text: str, keyword: str, before: int = 300, after: int = 2500, limit: int = 8000) -> str:
    """Return the parts of `text` around each match of `keyword` (case-insensitive)."""
    lower_text, lower_kw = text.lower(), keyword.lower()
    pieces, pos, last_end = [], 0, -1
    while len("\n...\n".join(pieces)) < limit:
        i = lower_text.find(lower_kw, pos)
        if i == -1:
            break
        start, end = max(0, i - before), min(len(text), i + after)
        if start <= last_end:              # overlaps the previous piece: extend it instead
            pieces[-1] += text[last_end:end]
        else:
            pieces.append(text[start:end])
        last_end, pos = end, end
    if not pieces:
        return f'"{keyword}" does not appear in this article. Try another keyword, or no keyword.'
    return "\n...\n".join(pieces)[:limit]


def _download_from_scoring_api(task_id: str) -> str:
    """Download a task's file from the course scoring API. Raises on failure."""
    url = f"{DEFAULT_API_URL}/files/{task_id}"
    with requests.get(url, stream=True, timeout=30) as resp:
        resp.raise_for_status()
        target = Path(tempfile.gettempdir()) / "avon_downloads"
        target.mkdir(parents=True, exist_ok=True)

        disposition = resp.headers.get("Content-Disposition", "")
        match = re.search(r'filename="?([^";]+)"?', disposition)
        filename = match.group(1) if match else task_id
        target = target / Path(filename).name

        with target.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)

    return str(target)


def download_file(task_id: str, file_name: str) -> str:
    """Download a question's attached file and return its local path.

    Tries the course scoring API first. If that fails, falls back to the
    GAIA dataset on Hugging Face. Raises an error if both fail.
    """
    try:
        return _download_from_scoring_api(task_id)
    except requests.exceptions.RequestException as api_error:
        print(f"Scoring API could not provide the file ({api_error}). Trying the GAIA dataset.")

    return hf_hub_download(
        repo_id=GAIA_REPO_ID,
        repo_type="dataset",
        filename=f"{GAIA_FILES_FOLDER}/{file_name}",
        token=os.getenv("HF_TOKEN"),
    )

@tool
def media_tool(question: str, path: str = "", url: str = "") -> str:
    """Ask a question about an audio (.mp3) or image (.png/.jpg) file, or a YouTube video.
    question: what you need from the media, e.g. 'Transcribe this recording word for word'.
    path: the local file path given in the note (for attached files).
    url: a YouTube link from the question (for videos).
    Give either path or url, not both."""
    if not path and not url:
        return "Error: give media_tool either a path (attached file) or a url (YouTube link)."

    try:
        if url:
            # Gemini fetches YouTube videos itself, so we only pass the link
            media_block = {"type": "media", "file_uri": url, "mime_type": "video/mp4"}
        else:
            mime, _ = mimetypes.guess_type(path)
            if mime is None:
                return f"Error: unknown file type for {path}."
            with open(path, "rb") as f:
                data = base64.b64encode(f.read()).decode()
            media_block = {"type": "media", "mime_type": mime, "data": data}

        msg = HumanMessage(content=[
            {"type": "text", "text": question},
            media_block,
        ])
        answer = extract_text(chat.invoke([msg]).content).strip()
        return answer or "Error: the model returned no text for this media. Try a more specific question."

    except FileNotFoundError:
        return f"Error: no file at {path}. Use the exact path from the note."
    except Exception as e:
        return f"Error: media_tool failed because {e}"

def extract_text(content) -> str:
    """Gemini returns either a string or a list of blocks; return just the text."""
    if isinstance(content, list):
        return "".join(b["text"] for b in content if isinstance(b, dict) and b.get("type") == "text")
    return content


tools = [search_tool, python_tool, wikipedia_tool, web_page_tool, media_tool]


# --- 3. LLM Setup ---
chat = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite", 
    temperature=0, 
    max_retries=10
)
chat_with_tools = chat.bind_tools(tools)


# --- 4. Nodes ---
def assistant(state: AgentState):
    sys_msg = SystemMessage(
        content=(
            "You are a general AI assistant answering questions from the GAIA benchmark. "
            "Use the provided tools whenever they help: search the web, read web pages and "
            "Wikipedia, and run Python for any calculation, counting, or file processing. "
            "If the question includes a note about an attached file, follow that note's "
            "instructions to open the file.\n\n"
            "When you are done, reply with ONLY the final answer, with no explanation, "
            "no reasoning, and no extra words.\n\n"
            "Your final answer must be a number, OR as few words as possible, OR a "
            "comma-separated list of numbers and/or strings.\n"
            "- Numbers: write digits only. Do not use commas as thousands separators, and "
            "do not add units such as $ or % unless the question asks for them.\n"
            "- Strings: do not use articles (a, an, the) or abbreviations (for example, "
            "write city names in full), and write digits in plain text unless the question "
            "says otherwise.\n"
            "- Lists: apply the rules above to each item, depending on whether it is a "
            "number or a string.\n"
            "- If the question asks for a specific format (for example 'first name only', "
            "'rounded to the nearest thousand', 'in alphabetical order', or 'no whitespace'), "
            "follow it exactly; it overrides the rules above.\n"
            "- After a search, open the most relevant result with web_page_tool rather than "
            "searching again with slightly different words.\n"
            "- If a tool returns the same error twice, try a different tool or approach.\n"
            "- For Wikipedia, use wikipedia_tool with a keyword (such as a section name like "
            "'Discography' or a term from the question) to jump to the part you need.\n"
            "- Only call python_tool to compute or process something, not to write notes.\n"
            "- Write list items in lowercase unless they are proper nouns.\n"
            "- For a YouTube link in the question, use media_tool with url set to the link.\n"
            "- Do not end the answer with a period or other punctuation unless it is part of the answer.\n"
            "- If the question asks about a specific date ('as of July 2023'), pages may have changed since. "
            "Open an archived copy with web_page_tool: https://web.archive.org/web/YYYYMMDD/<original URL>.\n"
            "- Use quotes in search queries sparingly. If a search returns no results, remove the quotes before trying again.\n"
            "- When listing items from a source, copy each item's wording exactly, including descriptive words; only drop quantities and measurements.\n"
            "- Separate list items with a comma followed by a space.\n"
            "- Once a tool result gives you the answer, check it at most once, then reply.\n"
            "- When the question names a specific source (book, edition, course, version or date), check that the page you opened "
            "matches it (title, author, collection) before using it. If it doesn't, look for the exact source instead.\n"
            "- Only answer with names or numbers that appear in a tool result. If you could not find the information, "
            "say your best guess comes from the closest source you read, never from memory alone.\n"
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


    def __call__(self, question: str, task_id: str = "", file_name: str = "") -> str:
        question = self.build_message(question, task_id, file_name)
        langfuse_handler = CallbackHandler()
        messages = [HumanMessage(content=question)]
        try:
            for state in self.graph.stream({"messages": messages},
                config={"recursion_limit": 30, 
                        "callbacks": [langfuse_handler],
                        "run_name": f"avon-{task_id[:8]}",
                },
                stream_mode="values"):
                messages = state["messages"]          # always the latest full state
        except GraphRecursionError:
            print("Hit the recursion limit; asking for a best guess.")


        last = messages[-1]
        is_final_answer = isinstance(last, AIMessage) and not last.tool_calls
        final_answer = extract_text(last.content).strip() if is_final_answer else ""

        if not final_answer:
            if isinstance(last, AIMessage) and last.tool_calls:
                messages = messages[:-1]   # drop the unanswered tool call
            try:
                retry = chat.invoke(
                    messages + [HumanMessage(content="Give your best final answer now. Reply with only the answer.")],
                    config = {"callbacks":[langfuse_handler]},
                )       
                final_answer = extract_text(retry.content).strip()
            except Exception as e:
                print(f"Fallback failed: {e}")
                final_answer = ""
            
        final_answer = final_answer.rstrip(".")
        print(f"Avon is returning an answer: {final_answer}")
        get_client().flush()
        return final_answer

    def build_message(self, question: str, task_id: str, file_name: str | None) -> str:
        """
        Return the text sent to the model: the question, plus a note about any attached file.
        """
        global _search_count
        _search_count = 0
        if not file_name:
            return question

        try:
            path = download_file(task_id, file_name)
        except Exception as e:
            return (
                f"{question}\n\n"
                f"Note: this question has an attached file ({file_name}), "
                f"but it could not be downloaded: {e}"
            )

        return (
            f"{question}\n\n"
            f"Note: the attached file ({file_name}) has been downloaded to {path}. "
            f"{file_instructions(path)} "
            "The file and the question together contain all the information you need: "
            "do not search the web about the file, and if something seems missing, "
            "use the most reasonable reading of the question and answer."
        )

