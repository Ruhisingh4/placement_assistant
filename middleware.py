"""Checks and logging applied to every web request before it reaches the agent."""
import json
import logging

MAX_BODY = 10_000
MAX_QUERY = 1_000
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("assistant")


class BadRequest(Exception):
    pass


def check_local(headers, port):
    """Only accept requests addressed to this local server (tools can perform actions)."""
    if headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
        raise BadRequest("Unexpected Host header")


def parse_query(headers, stream):
    if not headers.get("Content-Type", "").startswith("application/json"):
        raise BadRequest("Content-Type must be application/json")
    try:
        length = int(headers.get("Content-Length", 0))
        if not 0 < length <= MAX_BODY:
            raise BadRequest("Request body is empty or too large")
        query = json.loads(stream.read(length).decode("utf-8"))["query"].strip()
    except (ValueError, KeyError, TypeError, AttributeError):
        raise BadRequest('Send JSON like {"query": "..."}')
    if not query or len(query) > MAX_QUERY:
        raise BadRequest(f"Query must be 1 to {MAX_QUERY} characters")
    return query
