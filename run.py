"""Smart Placement & Internship Cell Assistant.

Usage: python run.py --queries queries.json --out results.json

Grounded tool-calling agent: all policy docs go into the system prompt (or retrieved chunks if USE_RAG),
tools are auto-discovered from tools_stub.py, and the model must finish with submit_answer.
"""
import argparse
import inspect
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import llm
import rag

ROOT = Path(__file__).resolve().parent
DOCS_DIR = ROOT / "docs"
MAX_STEPS = 8
MAX_DOC_CHARS = 120_000
# RAG switch: False = send every document (small dataset). True = retrieve only matching chunks (big dataset).
# Change the default here, or set the USE_RAG environment variable to "true" or "false".
USE_RAG = os.environ.get("USE_RAG", "false").strip().lower() == "true"
TOP_K = 5

SEARCH = {
    "name": "search_policies",
    "description": "Search the policy documents for more text. Use it when the excerpts shown do not cover the "
                   "question, including after a tool result raises a new policy point.",
    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
}

# Hand-written descriptions (what each tool takes and is for). No policy facts here.
TOOL_DOCS = {
    "check_eligibility": "Read-only. Takes a student ID. Returns the student's record (CGPA, backlogs, attendance, "
                         "CRP hours, portal and resume flags, offers held), GENERAL placement eligibility with reasons, "
                         "placement status and best offer tier. Not company-specific: it does not check a company's "
                         "cut-off or the tier rule for a particular drive.",
    "check_drive_status": "Read-only. Takes a COMPANY NAME. Returns role, total and fixed pay, tier (may be null), "
                          "company CGPA cut-off, whether registration is open, hours to registration close, "
                          "hours to the drive, and any note.",
    "check_application_status": "Read-only. Takes a student ID AND a company name. Returns that application's status.",
    "register_for_drive": "[ACTION] Takes student ID and company name. Validates eligibility, registration window, "
                          "company cut-off, tier rule and duplicates itself, then registers or returns the reasons. "
                          "Only when the user clearly instructs to register.",
    "withdraw_from_drive": "[ACTION] Takes student ID and company name. Withdraws an active registration and returns "
                           "hours to the drive. Does not decide the penalty. Only when the user clearly instructs to withdraw.",
    "raise_ticket": "[ACTION] Creates a helpdesk ticket from a category and a description of the problem; student ID "
                    "is optional. Only when the user clearly asks to raise one and has described the problem.",
    "get_ticket_status": "Read-only. Takes a ticket ID. Returns the ticket's status and details.",
}

JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}

SUBMIT = {
    "name": "submit_answer",
    "description": "Give the final reply to the student. Always finish by calling this.",
    "parameters": {
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": ["answered", "assumed", "clarify", "no_answer"]},
            "answer": {"type": "string", "description": "The reply shown to the student."},
            "docs_used": {"type": "array", "items": {"type": "string"},
                          "description": "File names of the documents the answer relies on."},
            "reasoning": {"type": "string", "description": "Short justification."},
        },
        "required": ["status", "answer", "docs_used", "reasoning"],
    },
}

RULES = """You are the Placement & Internship Cell Assistant of Atlas SkillTech University.

GROUNDING
- Use ONLY facts in the POLICY DOCUMENTS below or in tool results from this conversation. No general knowledge, no guesses.
- If neither covers the question, or the question assumes something the documents and tools do not support, say so plainly and use status=no_answer. Do not pad it with loosely related policy.
- If the documents clearly contradict a premise in the question, correct it from the document (status=answered).
- Report tool errors and "not found" results honestly. Never fill in missing values.
- Keep wording exact: do not turn "usually" into a fixed rule, and respect boundaries such as "or more", "within", "below".

TOOLS
- Decide from the query whether you need documents, tools, or both.
- A question ("Can I register?", "What happens if I withdraw?") uses read-only tools only.
- A direct instruction ("Register me", "Withdraw me", "Raise a ticket") is an action: call the [ACTION] tool.
- Never call an [ACTION] tool on an assumption, a hypothetical, or with an invented value.
- For a direct registration instruction with both ID and company, call register_for_drive straight away (it validates itself) and report its result and reasons.
- For a direct withdrawal instruction, call withdraw_from_drive and state the penalty that applies from the returned time left and the withdrawal rules.
- If the user set a condition ("only if there is no penalty"), check it with read-only tools first and act only if it holds.

MIXED QUERIES
- Call the tools, then apply the policy that the result triggers, and compare the numbers explicitly.
- For "can this student sit for this company", check the student first. If they already fail general eligibility, that settles it: no drive lookup is needed. Otherwise also check the drive: company cut-off, drive status, and the one-offer tier rule against any offer held.
- Use check_application_status only when the question is about the status of an application or registration.
- If a drive's tier is empty or null, work it out from the FIXED pay in the tool result using the CTC definition and tier documents, and say the Placement Cell makes the final call when the breakup is unclear.
- For withdrawal, use the time left before the drive from the tool result, and any earlier late withdrawals if shown, to pick the matching penalty. If something needed is not shown (such as earlier late withdrawals), state the outcome for each possible case and say what it depends on.

AMBIGUITY
- If a required ID or company name is missing, or readings differ materially, ask ONE clarifying question (status=clarify). Never invent an ID.
- Only for a low-risk lookup with an obvious reading, answer and begin with "Assumption: ..." (status=assumed).
- A general policy question does not need a student ID.

FINISH
- Always finish with submit_answer. Answer concisely and directly, including the key numbers.
- Include the directly linked condition from the same policy that the student needs next (a follow-on deadline or consequence).
- Write the answer as plain sentences in one short paragraph: no markdown, bullet points or line breaks.
- docs_used: the smallest set of documents the answer actually relies on. If tool results alone answer the question (for example they already state the reasons or status), leave it empty.
- A personal lookup such as "am I eligible?" that the tool result answers with its own reasons needs no document.
- When a document is needed, cite the one specific to the point that decides the answer, not a general one that only mentions it.
- Call only the tools the answer needs."""


def load_docs():
    docs = {p.name: p.read_text(encoding="utf-8-sig").strip() for p in sorted(DOCS_DIR.glob("*.txt"))}
    if not docs:
        raise SystemExit(f"No .txt files found in {DOCS_DIR}")
    return docs


def format_docs(docs):
    return "\n\n".join(f"=== {n} ===\n{t}" for n, t in docs.items())


def load_tools():
    """Discover the public functions of tools_stub.py, so any copy of the stub works."""
    sys.path.insert(0, str(ROOT))
    import tools_stub
    return {name: fn for name, fn in inspect.getmembers(tools_stub, inspect.isfunction)
            if not name.startswith("_") and fn.__module__ == tools_stub.__name__}


def declare(name, fn):
    props, required = {}, []
    for p in inspect.signature(fn).parameters.values():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        kind = JSON_TYPES.get(p.annotation, "string")
        props[p.name] = {"type": kind}
        if kind == "array":
            props[p.name]["items"] = {"type": "string"}
        if p.default is p.empty:
            required.append(p.name)
    parts = [TOOL_DOCS.get(name, ""), (inspect.getdoc(fn) or ""), f"Signature: {name}{inspect.signature(fn)}"]
    decl = {"name": name, "description": " ".join(x for x in parts if x)}
    if props:
        decl["parameters"] = {"type": "object", "properties": props, "required": required}
    return decl


def run_tool(tools, name, args):
    """Return (result, succeeded)."""
    if name not in tools:
        return {"error": f"unknown tool {name}"}, False
    try:
        result = tools[name](**args)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}, False
    ok = not (isinstance(result, dict) and result.get("error"))
    return json.loads(json.dumps(result, default=str)), ok


def build_source(status, docs_used, docs, tools_ran):
    """The source string is built by code, so the model cannot invent a citation."""
    if status in ("clarify", "no_answer"):
        return "none"
    cited = []
    for d in docs_used or []:
        name = str(d).replace("\\", "/").split("/")[-1].strip()
        if not name.endswith(".txt"):
            name += ".txt"
        if name in docs and name not in cited:
            cited.append(name)
    parts = [f"document: {n}" for n in cited]
    parts += [f"tool: {n}" for n in dict.fromkeys(tools_ran)]
    return " + ".join(parts) or "none"


def answer_query(query, tools):
    all_docs = load_docs()
    # Very large document sets use retrieval even if the switch is off.
    use_rag = USE_RAG or sum(map(len, all_docs.values())) > MAX_DOC_CHARS
    docs = rag.search(all_docs, query, TOP_K) if use_rag else all_docs  # what the model can see and cite
    system = (f"{RULES}\n\nToday is {datetime.now():%A, %d %B %Y, %H:%M}.\n\n"
              f"POLICY DOCUMENTS\n{format_docs(docs)}")
    declarations = [declare(n, f) for n, f in tools.items()] + [SUBMIT]
    if use_rag:
        system += ("\n\nOnly retrieved excerpts are shown above. Call search_policies for anything missing "
                   "before saying it is not covered; its results count as policy documents.")
        declarations.append(SEARCH)
    contents = [{"role": "user", "parts": [{"text": query}]}]
    tools_ran, log = [], []

    for step in range(MAX_STEPS):
        config = {"mode": "ANY"}
        if step == MAX_STEPS - 1:
            config["allowedFunctionNames"] = ["submit_answer"]
        response = llm.generate({
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": contents,
            "tools": [{"functionDeclarations": declarations}],
            "toolConfig": {"functionCallingConfig": config},
            "generationConfig": {"temperature": 0},
        })
        content = (response.get("candidates") or [{}])[0].get("content") or {}
        calls = [p["functionCall"] for p in content.get("parts", []) if "functionCall" in p]
        if not calls:
            continue

        final = next((c for c in calls if c["name"] == "submit_answer"), None)
        others = [c for c in calls if c["name"] != "submit_answer"]
        # If tools and submit_answer arrive together, run the tools first and ask again.
        if final and not others:
            a = final.get("args", {})
            status = a.get("status", "no_answer")
            reasoning = f"status={status}. {a.get('reasoning', '')}"
            if log:
                reasoning += " Tool calls: " + "; ".join(log)
            return {"query": query, "answer": a.get("answer", ""),
                    "source": build_source(status, a.get("docs_used"), docs, tools_ran),
                    "confidence_or_reasoning": reasoning}

        contents.append(content)  # sent back unchanged (keeps Gemini's thought signatures)
        replies = []
        for call in calls:
            name, args = call["name"], call.get("args") or {}
            if name == "submit_answer":
                result = {"error": "Not accepted yet: read the tool results, then call submit_answer again."}
            elif name == "search_policies" and use_rag:
                found = rag.search(all_docs, str(args.get("query", "")), TOP_K)
                for doc, text in found.items():
                    if text not in docs.get(doc, ""):
                        docs[doc] = f"{docs.get(doc, '')}\n{text}".strip()
                result = format_docs(found) or "No matching policy text."
                log.append(f"search_policies({json.dumps(args)})")  # retrieval, so not listed as a tool source
            else:
                result, ok = run_tool(tools, name, args)
                if ok:
                    tools_ran.append(name)
                log.append(f"{name}({json.dumps(args)}){'' if ok else ' [error]'}")
            reply = {"name": name, "response": {"result": result}}
            if call.get("id"):
                reply["id"] = call["id"]
            replies.append({"functionResponse": reply})
        contents.append({"role": "user", "parts": replies})

    return {"query": query, "answer": "I could not produce a reliable answer to this query.",
            "source": "none", "confidence_or_reasoning": "No final answer within the step limit. " + "; ".join(log)}


def save(path, results):
    Path(path).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


def answer_all(queries, out=None):
    llm.api_key()
    tools = load_tools()
    results = []
    for i, q in enumerate(queries, 1):
        try:
            results.append(answer_query(q, tools))
        except Exception as e:
            results.append({"query": q, "answer": "Sorry, this query could not be processed.",
                            "source": "none", "confidence_or_reasoning": f"Runtime error: {e}"})
        print(f"[{i}/{len(queries)}] {results[-1]['source']}", file=sys.stderr)
        if out:
            save(out, results)  # saved after every query, so partial output is never lost
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", required=True, help="JSON list of query strings")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    queries = json.loads(Path(args.queries).read_text(encoding="utf-8-sig"))
    save(args.out, answer_all(queries, args.out))


if __name__ == "__main__":
    main()
