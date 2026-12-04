"""Connects the web app to the agent in run.py."""
from middleware import log
import run

_tools = None


def get_tools():
    global _tools
    if _tools is None:
        _tools = run.load_tools()
    return _tools


def handle_query(query):
    """Return (HTTP status, response dict)."""
    try:
        result = run.answer_query(query, get_tools())
    except (Exception, SystemExit) as e:
        log.error("query failed: %s", e)
        return 500, {"query": query, "answer": "Sorry, this query could not be processed.",
                     "source": "none", "confidence_or_reasoning": str(e)}
    log.info("query=%r source=%s", query, result["source"])
    return 200, result
