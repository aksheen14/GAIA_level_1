import json
from agent import Avon

q = {x["task_id"]: x for x in json.load(open("questions.json"))}["cabe07ed-9eca-40ea-8ead-410ef5e83f91"]
print(repr(Avon()(q["question"], q["task_id"], q.get("file_name", ""))))