# Smart Placement & Internship Cell Assistant

## Setup
1. Put `tools_stub.py` and `qna.csv` in this folder.
2. `python -m pip install -r requirements.txt`
3. PowerShell: `$env:GEMINI_API_KEY = "your-key"`

## Run
- Required CLI: `python run.py --queries my_tests.json --out results.json`
- Evaluation: `python eval.py --csv qna.csv`
- Web demo: `python app.py`, then open http://127.0.0.1:8000

## RAG switch
Off by default (all documents are sent). For a large dataset run `$env:USE_RAG = "true"`, or change the default in `run.py`. To turn it off: `$env:USE_RAG = "false"`.

## Files
| File | Role |
|---|---|
| run.py | Agent: loads docs and tools, tool-calling loop, builds source, CLI |
| rag.py | Keyword retrieval used when USE_RAG is on |
| llm.py | Gemini REST client with retries |
| app.py | Local web server |
| middleware.py | Request checks and logging |
| controller.py | Passes web requests to the agent |
| index.html | Web page |
| eval.py | Judge, exact match, token F1, source match |
| my_tests.json | 8 own test queries (check student and ticket IDs against the stub) |
| docs/ | 14 policy files |
| WRITEUP.md | Design write-up |
