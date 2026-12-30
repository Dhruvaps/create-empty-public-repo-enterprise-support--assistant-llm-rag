"""Enterprise support/deployment assistant: RAG retrieval + structured tool calling.

Stdlib only. Optional LLM: if OPENAI_API_KEY is set, the retrieved context and
tool result are sent to an OpenAI-compatible chat endpoint for phrasing.
Without a key, a deterministic fallback answers from retrieved docs + tools,
so the demo and tests run anywhere with no credentials.
"""
import json, math, os, re, urllib.request
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

# ---- Tool schemas (OpenAI function-calling format) ----
TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "lookup_ticket",
        "description": "Look up a support/deployment ticket by ID and return status, owner, priority.",
        "parameters": {"type": "object", "properties": {
            "ticket_id": {"type": "string", "description": "e.g. TKT-1042"}},
            "required": ["ticket_id"]}}},
    {"type": "function", "function": {
        "name": "check_service_status",
        "description": "Check health/status of a named service.",
        "parameters": {"type": "object", "properties": {
            "service": {"type": "string"}}, "required": ["service"]}}},
    {"type": "function", "function": {
        "name": "escalate_ticket",
        "description": "Escalate a ticket to the on-call deployment engineer with a reason.",
        "parameters": {"type": "object", "properties": {
            "ticket_id": {"type": "string"}, "reason": {"type": "string"}},
            "required": ["ticket_id", "reason"]}}},
]

def _load(name):
    return json.loads((DATA / name).read_text())

TICKETS = {t["id"]: t for t in _load("tickets.json")}
SERVICES = _load("services.json")
DOCS = _load("docs.json")

def lookup_ticket(ticket_id):
    t = TICKETS.get(ticket_id.upper())
    return t or {"error": f"ticket {ticket_id} not found"}

def check_service_status(service):
    s = SERVICES.get(service.lower())
    return {"service": service.lower(), **s} if s else {"error": f"unknown service {service}"}

def escalate_ticket(ticket_id, reason):
    if ticket_id.upper() not in TICKETS:
        return {"error": f"ticket {ticket_id} not found"}
    return {"ticket_id": ticket_id.upper(), "escalated_to": "on-call deployment engineer",
            "reason": reason, "status": "escalated"}

TOOLS = {"lookup_ticket": lookup_ticket, "check_service_status": check_service_status,
         "escalate_ticket": escalate_ticket}

def call_tool(name, args):
    """Validate against schema required fields, then dispatch."""
    schema = next(s for s in TOOL_SCHEMAS if s["function"]["name"] == name)
    required = schema["function"]["parameters"]["required"]
    missing = [r for r in required if r not in args]
    if missing:
        return {"error": f"missing required arguments: {missing}"}
    return TOOLS[name](**{k: args[k] for k in required})

# ---- TF-IDF retrieval (RAG) ----
def _tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())

class Retriever:
    def __init__(self, docs):
        self.docs = docs
        self.tf = [Counter(_tokens(d["title"] + " " + d["body"])) for d in docs]
        df = Counter()
        for tf in self.tf:
            df.update(tf.keys())
        n = len(docs)
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1 for t, c in df.items()}

    def search(self, query, k=2):
        q = Counter(_tokens(query))
        scored = []
        for doc, tf in zip(self.docs, self.tf):
            score = sum(q[t] * tf.get(t, 0) * self.idf.get(t, 0) ** 2 for t in q)
            norm = math.sqrt(sum((c * self.idf.get(t, 0)) ** 2 for t, c in tf.items())) or 1
            scored.append((score / norm, doc))
        return [d for s, d in sorted(scored, key=lambda x: -x[0])[:k] if s > 0]

RETRIEVER = Retriever(DOCS)

# ---- Agent: route -> tool call + retrieval -> answer ----
def plan_tools(question):
    """Deterministic planner (LLM planner can replace this; schemas stay same)."""
    q = question.lower()
    calls = []
    m = re.search(r"tkt-\d+", q)
    if m and ("escalat" in q or "urgent" in q):
        calls.append(("escalate_ticket", {"ticket_id": m.group(0).upper(), "reason": question}))
    elif m:
        calls.append(("lookup_ticket", {"ticket_id": m.group(0).upper()}))
    for svc in SERVICES:
        if svc in q:
            calls.append(("check_service_status", {"service": svc}))
    return calls

def _llm_phrase(question, context, tool_results):
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        return None
    payload = {"model": os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
               "messages": [{"role": "system", "content": "Answer only from the context and tool results. Cite doc titles."},
                            {"role": "user", "content": f"Question: {question}\nContext: {context}\nTool results: {json.dumps(tool_results)}"}],
               "tools": TOOL_SCHEMAS}
    req = urllib.request.Request("https://api.openai.com/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)["choices"][0]["message"]["content"]

def ask(question):
    docs = RETRIEVER.search(question)
    tool_results = [{"tool": n, "args": a, "result": call_tool(n, a)} for n, a in plan_tools(question)]
    context = "\n".join(f"[{d['title']}] {d['body']}" for d in docs)
    llm_answer = _llm_phrase(question, context, tool_results)
    if llm_answer:
        answer = llm_answer
    else:
        parts = []
        for tr in tool_results:
            parts.append(f"{tr['tool']}: {json.dumps(tr['result'])}")
        for d in docs:
            parts.append(f"From '{d['title']}': {d['body']}")
        answer = "\n".join(parts) or "I don't have information on that in the knowledge base."
    return {"question": question, "answer": answer,
            "retrieved": [d["title"] for d in docs], "tool_calls": tool_results}

if __name__ == "__main__":
    import sys
    print(json.dumps(ask(" ".join(sys.argv[1:]) or "What is the status of TKT-1042?"), indent=2))
