import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from agent import ask, call_tool, RETRIEVER, TOOL_SCHEMAS

class TestAgent(unittest.TestCase):
    def test_tool_schemas_structured(self):
        names = {s["function"]["name"] for s in TOOL_SCHEMAS}
        self.assertEqual(names, {"lookup_ticket","check_service_status","escalate_ticket"})
        for s in TOOL_SCHEMAS:
            self.assertIn("required", s["function"]["parameters"])
    def test_lookup_ticket(self):
        self.assertEqual(call_tool("lookup_ticket", {"ticket_id":"TKT-1042"})["priority"], "P1")
    def test_missing_arg_rejected(self):
        self.assertIn("error", call_tool("lookup_ticket", {}))
    def test_unknown_ticket(self):
        self.assertIn("error", call_tool("lookup_ticket", {"ticket_id":"TKT-9999"}))
    def test_retrieval_rollback(self):
        docs = RETRIEVER.search("how do I roll back a failed deployment?")
        self.assertEqual(docs[0]["title"], "Deployment rollback runbook")
    def test_ask_combines_tool_and_rag(self):
        r = ask("What is the status of TKT-1042 and how do I troubleshoot API integration?")
        self.assertEqual(r["tool_calls"][0]["tool"], "lookup_ticket")
        self.assertTrue(r["retrieved"])
        self.assertIn("TKT-1042", r["answer"] + str(r["tool_calls"]))
    def test_escalation(self):
        r = ask("Please escalate TKT-1042, it is urgent")
        self.assertEqual(r["tool_calls"][0]["result"]["status"], "escalated")
    def test_service_status(self):
        r = ask("Is routing healthy?")
        self.assertEqual(r["tool_calls"][0]["result"]["status"], "degraded")

if __name__ == "__main__":
    unittest.main()
