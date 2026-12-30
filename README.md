# Enterprise Support & Deployment Assistant — LLM Tool Calling + RAG

I'm Dhruva PS, a final-year BE CSE student at NMIT Bengaluru (graduating 2027) and a Systems Engineer Intern at Evertz Microsystems. I built this small project to learn, hands-on, how forward deployed engineering tools work: an assistant that answers deployment/support questions by retrieving from a knowledge base and calling structured tools, instead of guessing.

## What I built

- **RAG retrieval** — I implemented TF-IDF retrieval over deployment runbooks (rollback, API integration troubleshooting, HA failover, escalation policy) so answers are grounded in documents, with the source title cited.
- **Structured tool calling** — I defined three tools in OpenAI function-calling schema format: `lookup_ticket`, `check_service_status`, and `escalate_ticket`, with required-argument validation before dispatch.
- **Agent loop** — my agent plans tool calls from the question, runs them, retrieves relevant docs, and combines both into one answer.
- **Optional LLM phrasing** — if `OPENAI_API_KEY` is set, the retrieved context and tool results are sent to an OpenAI-compatible chat endpoint (with the same tool schemas) to phrase the final answer. Without a key, a deterministic fallback answers from the docs and tool results, so it runs and tests anywhere with no credentials. This is a local learning project, not a production deployment.

## Run it

```bash
python3 src/agent.py "What is the status of TKT-1042 and how do I troubleshoot API integration?"
python3 src/agent.py "Please escalate TKT-1042, it is urgent"
python3 src/agent.py "How do I roll back a failed deployment?"
```

## Test it

```bash
python3 -m unittest discover -s tests -v
```

8 tests cover tool schemas, argument validation, ticket lookup, escalation, service status, TF-IDF retrieval ranking, and the combined tool+RAG answer. No dependencies beyond the Python standard library.

## What I learned / next

Tool schemas and validation matter more than the prompt: the model (or planner) proposes, but my code decides what actually runs. Next I want to swap TF-IDF for embeddings, add a real LLM planner, and put a small web UI in front of it.

— Dhruva PS · dhruvaps94@gmail.com · Bengaluru
