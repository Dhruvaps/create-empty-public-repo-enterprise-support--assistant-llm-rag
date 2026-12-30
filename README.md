# Enterprise Support Assistant — LLM Tool Calling + RAG

A small AI assistant that answers deployment and support questions. Instead of guessing, it searches a knowledge base of runbooks (RAG) and calls structured tools to look up real data — like how a support engineer works.

Built by me, Dhruva PS, to learn how forward deployed engineering tools work hands-on.

## What it does

- **Answers from documents (RAG)** — searches deployment runbooks (rollback, API troubleshooting, HA failover, escalation policy) using TF-IDF and cites the source document
- **Calls tools** — 3 tools defined in OpenAI function-calling format:
  - `lookup_ticket` — find a support ticket by ID
  - `check_service_status` — check if a service is up/down
  - `escalate_ticket` — escalate a ticket to the deployment team
- **Validates before calling** — checks tool arguments against the schema, rejects missing/invalid inputs
- **Optional LLM** — if you set an `OPENAI_API_KEY`, the LLM phrases the final answer. Without a key it still works with a simple fallback, so anyone can run it
- **Tested** — 8 unit tests covering tools, validation, retrieval and the full answer flow

## How to run

No installation needed — pure Python standard library.

```bash
# Ask a question
python3 src/agent.py "How do I roll back a failed deployment?"

# Ask about a ticket
python3 src/agent.py "What is the status of ticket TKT-1042?"

# Run the tests
python3 -m unittest discover -s tests -v
```

Optional, for LLM-phrased answers:

```bash
export OPENAI_API_KEY=your_key_here
python3 src/agent.py "HA failover validation failed twice, what next?"
```

## Example output

Question: *"How do I roll back a failed deployment?"*

The assistant retrieves the **Deployment rollback runbook** and answers with the steps — drain traffic, restore previous config, restart service, verify health checks — and names the document it used.

## Project structure

```
enterprise-support-assistant/
├── src/
│   └── agent.py        # RAG retrieval + tool calling + answer builder
├── data/
│   ├── docs.json       # Runbooks / knowledge base
│   ├── tickets.json    # Sample support tickets
│   └── services.json   # Sample service status data
├── tests/
│   └── test_agent.py   # 8 unit tests
└── README.md
```

## Notes

- This is a learning project, not a production system — the data is sample data
- TF-IDF retrieval is simple and explainable; in production I would use embeddings + a vector database
- Tool schemas follow the OpenAI function-calling format, so the same tools can be plugged into a real LLM agent

## Ideas for extending

- Embeddings-based retrieval instead of TF-IDF
- Add more tools (create ticket, restart service, check logs)
- Web UI with Streamlit
- Connect to a real ticketing API

## Author

**Dhruva P.S.** ([@Dhruvaps](https://github.com/Dhruvaps)) — BE CSE, NMIT Bengaluru (2027), Systems Engineer Intern at Evertz Microsystems
