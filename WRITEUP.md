# Smart Placement & Internship Cell Assistant — Write-up

## Architecture: full-context grounded tool-calling agent
`query → LLM (all 14 policy docs in system prompt + auto-discovered tools) → tool calls (0..n) → submit_answer → source built by code → JSON`

LLM: Gemini (`gemini-3.5-flash`, override with `GEMINI_MODEL`) over REST. Files: `run.py` (agent + required CLI), `llm.py` (API client), `eval.py`; optional web demo: `app.py` → `middleware.py` (input checks, logging) → `controller.py` → `run.py`, with `index.html`.

**Why this design?**
- **No RAG index.** The 14 docs are short, so putting all of them in the prompt costs little and removes the biggest RAG failure: the retriever missing the right chunk. Mixed queries often need two or three docs at once (for example, drive status + withdrawal + one-offer tier policy). A keyword top-k retriever switches on automatically only if the docs grow past about 120k characters.
- **Agent with tool calling, not routing rules.** We don't know ahead of time which queries need docs, tools or both, so the LLM decides. Mixed queries work naturally: call the tool, read the result, then apply the policy that result triggers.
- **Tools are auto-discovered** from `tools_stub.py` with `inspect` (name, signature, type hints, docstring). The examiner's copy works unchanged, and every call goes through their real functions, so it gets logged.
- **Tool descriptions written by hand.** The stubs have no docstrings, so `TOOL_DOCS` tells the LLM what each tool takes (student ID / **company name** / ticket ID) and what it is for. One example: `check_eligibility` is general eligibility, not per-company eligibility; company cut-off and tier come from `check_drive_status`.
- **Question vs action.** "Can I register for X?" only calls read-only checks. "Register me for X" calls `register_for_drive`, which validates everything itself. This keeps the logged tool calls clean.
- **Why not fine-tuning?** Policies change and tool values are live. Fine-tuning can't call tools, gives no source to cite, and there isn't enough data or time for it.

## Hallucination control
1. The system prompt says to use only facts from the docs or tool outputs, with no general knowledge.
2. A `no_answer` status lets the model refuse. False-premise and trick queries return `source: "none"`.
3. **Sources are set by code, not by the LLM.** Cited doc names are checked against real file names, and tools are taken from the actual execution log. A made-up citation can't reach the output.
4. Tool errors and "not found" results are reported honestly instead of being filled in.
5. Temperature is 0, and the reasoning field lists every tool call with its arguments so it can be audited.

## Ambiguity handling (policy)
- **Missing ID or materially different readings:** ask one clarifying question (`status=clarify`, `source=none`). IDs are never invented.
- **Action tools** (register, withdraw, raise ticket) are tagged `[ACTION]` and never run on an assumption. A direct registration goes straight to `register_for_drive`, which validates itself; a withdrawal answer states the penalty from the hours left and the withdrawal rules. A conditional request is checked with read-only tools first.
- **Low-risk lookups with an obvious reading:** answer, but start with `Assumption: …` (`status=assumed`). It never guesses silently.

## Evaluation (ways to evaluate)
| Method | What it measures |
|---|---|
| LLM-as-judge vs `qna.csv` (**implemented**, `eval.py`) | Semantic correctness: CORRECT / PARTIAL / WRONG |
| Token F1 / exact match (**implemented**) | Cheap lexical overlap, no LLM needed |
| Source-type accuracy (**implemented**) | doc / tool / mixed / none routing |
| Tool-call accuracy from the stub's log | Right function and right arguments, no unneeded action calls |
| Abstention precision/recall on trick queries | Hallucination rate |
| Clarification rate on ambiguous queries | Asks instead of guessing |
| Faithfulness check (every number in the answer appears in the docs or tool output) | Groundedness |
| Human review / latency / cost per query | UX and production readiness |

Run: `python eval.py --csv qna.csv` (report saved to `eval_report.json`).

**Results so far:** a 4-query smoke test with a temporary fake stub behaved as expected (doc, mixed with null tier, trick, ambiguous). The real `tools_stub.py` tools load and run; the full eval on `qna.csv` has **not completed yet** (API key rejected).

## Known limitations
- Behaviour depends on the LLM following the prompt. A weaker model may over-clarify or under-clarify.
- The doc citation is per file, not per sentence. The bot doesn't remember earlier turns, so a clarifying question ends the turn.
- Action tools really execute (against the mocks). In production there should be a confirm step before register or withdraw.
- Company lookup ignores case but needs the full name, so "Zenith" alone is not found.
- The stub keeps no history of late withdrawals, so first (warning) versus second (debarment) cannot be confirmed from tools.
- A drive with tier = null (BrightPay) is derived from fixed CTC using the docs, but the final tier is the Placement Cell's call, and the answer says so.
- Retrieval is keyword-based if the docs grow. A larger corpus would need embeddings and reranking.
