# Support Ticket Router
> **Status:** Work in progress - currently building v1 (classification and baseline comparison)

Classifies support tickets by category and priority with an LLM and compares it with an ML baseline (TF-IDF + Logistic Regression) on **F1, latency, cost**, and drafts replies based on FAQ documents using **RAG**.

## Motivation

LLMs will likely perform well on ticket classification but they are slow and expensive compared to classic models. This project measures whether the extra cost is worth it.

## Key features

Most ticket classifiers stop at accuracy. This project also:

- **Measures cost and latency**, not just F1, to decide if an LLM is worth it
- **Uses a hybrid approach** that sends only uncertain tickets to the LLM
- **Keeps a human in the loop**: drafts are reviewed before they are sent

## How it works

Ticket -> Classification (LR / LLM / Hybrid) -> FAQ search (ChromaDB) -> Draft reply (LLM) -> Human review

- **Classification:** category and priority
- **Retrieval:** the 3 most relevant FAQ chunks are retrieved from a vector database
- **Drafting:** the LLM writes a reply using only the retrieved chunks
- **Review:** the draft is approved or edited by a human

## Roadmap

- [ ] **v1:** LLM classification vs. TF-IDF + Logistic Regression baseline (F1, latency, cost), hybrid model
- [ ] **v2:** RAG-based reply drafts with ChromaDB
- [ ] **v3:** FastAPI backend and Streamlit demo
- [ ] **v4:** Evaluation, logging, Docker, deployment

## Tech stack

Python · scikit-learn · pandas · Anthropic Claude API · ChromaDB · FastAPI · Streamlit · Docker

## Structure

```
src/ticket_router/   # core package (classification, RAG, API)
scripts/            # one-off scripts (training, indexing, model comparison)
app/                # Streamlit demo
tests/              # unit tests
```


