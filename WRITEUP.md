# Smart Placement & Internship Cell Assistant: Write-up

## What I built
An agent that answers placement questions using the college's policy files and the functions in `tools_stub.py`.

`question -> Gemini (14 policy files + list of tools) -> tool calls if needed -> final answer -> JSON`

I used `gemini-3.5-flash-lite`, with `gemini-3.5-flash` as a fallback if it is busy or over quota. The main logic is in `run.py`, the API call is in `llm.py`, and `eval.py` does the testing. I also added a small web page (`app.py`) so it can be tried from a browser or Postman.

## Why I designed it this way
- **I didn't use RAG or a vector database.** There are only 14 short files, so I give the model all of them. This way it can't miss the right paragraph. For a large collection I added a switch (`USE_RAG`, off by default) that sends only the best-matching chunks using keyword search (`rag.py`); it also turns on by itself for very large files. It does not use a vector database.
- **I let the model choose the tools** instead of writing if-else rules, because I can't predict how students will phrase things. It can also read a tool result and then apply the matching policy.
- **Tools are picked up automatically** from `tools_stub.py`, so the examiner's copy works without changes. I wrote a short description for each one.
- **I didn't fine-tune a model.** Student data keeps changing, and a fine-tuned model can't fetch it or show where an answer came from.

## Stopping made-up answers
- The model may only use the policy files and tool results, with temperature set to 0.
- If the answer isn't there, it says so and the source is `none`.
- My code, not the model, writes the `source` field, using only real file names and tools that actually ran.
- If a student, drive or ticket isn't found, it says that plainly.

## Unclear questions
- If the student ID or company is missing, it asks for it.
- If the meaning is fairly obvious and nothing gets changed, it answers and starts with "Assumption:".
- It registers, withdraws or raises a ticket only when clearly asked to. "Can I register?" only checks.

## How I tested it
Ways to evaluate this kind of app include using an LLM as a judge, comparing sources, word overlap (token F1), exact match, checking tool-call logs, testing trick and unclear questions, measuring speed, and human review. I implemented the first four in `eval.py`.

**Baseline results on the 17 practice questions:**

| Correct | Partly correct | Wrong | Sources matched | Token F1 | Exact match |
|---|---|---|---|---|---|
| 15 | 2 | 0 | 14/17 | 0.415 | 0 |

- The two partly correct answers (PPO and offer letter) each left out a related detail.
- In the three source mismatches, the right sources were there along with extra ones.
- Exact match and F1 are low mainly because my answers are full sentences.
- Based on these results, I tightened the instructions given to the model.

I also wrote 8 questions of my own (`my_tests.json`), and they returned the expected sources and conclusions.

## Limitations
- The judge is the same model as the assistant, so it may grade generously.
- The free API quota can slow it down or make a question fail if both models are unavailable. The fallback model may word answers differently.
- It doesn't remember earlier messages.
- Actions happen straight away, without asking "are you sure?".
- The mock data doesn't record past late withdrawals, so it can't tell a first offence from a second.
- Company names need to be typed in full.
- For BrightPay, the tier is worked out from fixed pay, but the Placement Cell has the final say.
