from datasets import load_dataset
from dotenv import load_dotenv
import os
load_dotenv()  
HF_TOKEN = os.getenv("HF_TOKEN")

ds = load_dataset(
    "gaia-benchmark/GAIA",
    "2023_level1",
    split="validation",
    token=HF_TOKEN
)

with open("gaia_level1_questions.txt", "w", encoding="utf-8") as f:
    for i, row in enumerate(ds, 1):
        f.write(f"{i}. {row['Question'].replace(chr(10), ' ')}\n")