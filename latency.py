import statistics
import time

import requests

URL = "http://127.0.0.1:8000/ask"
QUESTIONS = [
    "What is the simple definition of Data Science?",
    "How much of a data scientist's time is spent cleaning data?",
    "Which free cloud notebook lets me use a GPU without installing anything locally?",
    "Which web frameworks are used to package a model for deployment?",
    "What is the difference between L1 and L2 regularization?",
]

requests.post(URL, json={"question": "warm up"}, timeout=120)   # first call is slower, so skip it

times = []
for q in QUESTIONS:
    t = time.perf_counter()
    r = requests.post(URL, json={"question": q}, timeout=120)
    ms = round((time.perf_counter() - t) * 1000)
    times.append(ms)
    print(f"{ms:6} ms  status {r.status_code}  {q[:55]}")
    time.sleep(2)   # stay under free-tier rate limits

print(f"\nOverall (client): average {statistics.mean(times):.0f} ms | min {min(times)} | max {max(times)}")