import random

from locust import HttpUser, between, task

QUESTIONS = [
    "What is the simple definition of Data Science?",
    "How much of a data scientist's time is spent cleaning data?",
    "Which free cloud notebook lets me use a GPU without installing anything locally?",
    "Which web frameworks are used to package a model for deployment?",
    "What is the difference between L1 and L2 regularization?",
]


class RagUser(HttpUser):
    wait_time = between(1, 3)   # each simulated user pauses 1-3 s between actions

    @task(5)
    def ask(self):
        q = random.choice(QUESTIONS)
        with self.client.post("/ask", json={"question": q}, name="/ask", catch_response=True) as r:
            if r.status_code != 200:
                r.failure(f"{r.status_code}: {r.text[:100]}")
            elif not r.json().get("answer"):
                r.failure("empty answer")

    @task(2)
    def search(self):
        self.client.post("/search", json={"question": random.choice(QUESTIONS)}, name="/search")

    @task(1)
    def documents(self):
        self.client.get("/documents", name="/documents")