import json
import time

import requests
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client()

JUDGE_MODEL = "gemini-3.5-flash-lite"
URL = "http://127.0.0.1:8000/ask"
NOT_FOUND = "couldn't find anything relevant"

# expected = the correct answer, written by you from the PDF
# expected = None means the PDF does NOT contain the answer (app should refuse)
# TESTS = [
#     {"q": "Explain the types of machine learning.",
#      "expected": "The main types are supervised learning (labeled data), unsupervised learning (unlabeled data), and reinforcement learning (learning from rewards)."},
#     {"q": "What is the difference between supervised and unsupervised learning?",
#      "expected": "Supervised learning uses labeled data to predict outputs, while unsupervised learning finds patterns in unlabeled data."},
#     {"q": "What is reinforcement learning?",
#      "expected": "Reinforcement learning is when an agent learns by interacting with an environment and receiving rewards or penalties."},
# ]
TESTS = [
    # 1. direct (page 1)
    {"q": "What is the simple definition of Data Science?",
     "expected": "Data Science is the process of collecting, cleaning, analyzing, and interpreting data to make informed decisions."},

    # 2. direct, fact appears twice (pages 2 and 4)
    {"q": "How much of a data scientist's time is spent cleaning data?",
     "expected": "About 80% of a data scientist's time."},

    # 3. paraphrased, tests semantic search (page 9; also the table on page 11)
    {"q": "Which free cloud notebook lets me use a GPU without installing anything locally?",
     "expected": "Google Colab, which offers free GPU/TPU access and is cloud-based with no local setup."},

    # 4. detail question (page 6)
    {"q": "Which web frameworks are used to package a model for deployment?",
     "expected": "Flask and FastAPI."},

    # 5. unanswerable, the app should refuse
    {"q": "What is the difference between L1 and L2 regularization?",
     "expected": None},
]


def judge(question, expected, answer, passage):
    """Ask Gemini to grade the answer against the expected answer and the source passage."""
    prompt = f"""You are grading a question-answering system.

Question: {question}
Expected answer: {expected}
System answer: {answer}
Source passage the system used:
{passage}

Grade two things:
1. correctness: "correct" if the system answer has the same meaning as the expected answer,
   "partial" if it is incomplete or only partly right, "incorrect" if it is wrong or contradicts it.
2. grounded: true if every claim in the system answer is supported by the source passage,
   false if it adds facts that are not in the passage.

Return only JSON: {{"correctness": "correct|partial|incorrect", "grounded": true, "reason": "one short sentence"}}"""
    resp = client.models.generate_content(
        model=JUDGE_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    return json.loads(resp.text)


points = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}
scores, grounded_flags, refusal_flags = [], [], []

for t in TESTS:
    print("\nQ:", t["q"])
    r = requests.post(URL, json={"question": t["q"]}, timeout=120)
    if r.status_code != 200:
        print("  error:", r.status_code, r.text[:150])
        continue
    data = r.json()
    answer = data["answer"]
    print("  answer:", answer[:200].replace("\n", " "))

    if t["expected"] is None:                      # should refuse
        ok = NOT_FOUND in answer.lower()
        refusal_flags.append(ok)
        print("  refused correctly:", ok)
    else:
        if NOT_FOUND in answer.lower():            # refused an answerable question
            scores.append(0.0)
            print("  wrongly refused -> incorrect")
        else:
            passage = data["sources"][0]["text"] if data["sources"] else ""
            try:
                g = judge(t["q"], t["expected"], answer, passage)
            except Exception as e:
                print("  judge failed:", e)
                continue
            scores.append(points.get(g["correctness"], 0.0))
            grounded_flags.append(bool(g["grounded"]))
            print(f"  {g['correctness']} | grounded={g['grounded']} | {g['reason']}")
    time.sleep(3)   # stay under free-tier rate limits

print("\n===== RESULTS =====")
if scores:
    print(f"Answer accuracy:   {sum(scores) / len(scores):.0%}  ({sum(scores)} / {len(scores)} points)")
if grounded_flags:
    print(f"Grounded in PDF:   {sum(grounded_flags)}/{len(grounded_flags)}")
if refusal_flags:
    print(f"Correct refusals:  {sum(refusal_flags)}/{len(refusal_flags)}")