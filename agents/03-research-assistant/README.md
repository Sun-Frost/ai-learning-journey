# Agents · 03 · Prove It: a research assistant with verifiable answers

An agent that searches the web and answers questions, where **every fact must carry an exact quote from a page it opened**. The quote is checked by code, not by another model. If it can't prove an answer, it says so.

Built with smolagents on a small free model (`gemini-3.5-flash-lite`) and free web search.

## Design principle

> The model proposes, the code verifies.

A model can't reliably tell "I read this" from "this sounds likely", but the program around it can: it ran every search and stored every page. So the guarantees live in code, and the prompt is only guidance.

| failure mode | control in code |
|---|---|
| made-up fact | the exact quote must appear in the stored page text |
| citing a page it only saw in search results | the program keeps its own record of opened pages |
| searching without reading | search is blocked after 3 calls until a page is opened |
| unverified answer at the step limit | the run is detected and the answer replaced with "I couldn't find it" |
| extra claims next to "I couldn't find it" | without proof, only one short sentence is accepted |

## Findings

**1. A framework guardrail with a gap.** smolagents runs `final_answer_checks` when the agent finishes normally, but not when it reaches `max_steps`. There, one last model call writes an answer without the custom instructions, and it is returned unchecked. In my first version, that produced three confident dataset recommendations that the agent had never looked up. [`step_limit_repro.py`](./step_limit_repro.py) reproduces it with no API key. It is a [known open report](https://github.com/huggingface/smolagents/issues/2686); this project handles it by checking the run state.

**2. Rejecting an answer improved the research.** A search result advertised 500 hours of speech recorded in Lebanon, and the agent quoted it. The check refused, because the page had never been opened. The agent then opened it and found that the provider holds no such dataset and records only on order. It left it out of its next answer.

**3. Memory needs a trust boundary.** The agent saves lessons about sources between runs. One lesson recommended a paid dataset for a question about *open* data, because the summarizer saw only the start of the page. Any later run would inherit that mistake. Two consequences: notes are treated as hints and never as proof, and the public app can read memory but not write it.

**4. "I don't know" has to be tested in both directions.** An agent that always gives up would pass any honesty test. So the evaluation pairs an answerable question with one that may have no good answer:

| question | result |
|---|---|
| Which dialects does the Casablanca dataset cover? Is Lebanese one of them? | correct, with a quote from the paper |
| Which open speech datasets include Lebanese Arabic? | "couldn't find a reliable answer", no invented datasets |

## Known limits

- **Quoted is not the same as true.** The check proves that a page says something, not that the page is right or that the quote fully supports the claim.
- One valid quote is enough for an answer to pass, even if another sentence has none.
- Only the first 6,000 characters of each page are read.
- The evaluation is two questions on one model: a demonstration, not a benchmark.

## What I would build next

1. A second step that judges whether each quote *supports* its claim, and checks every sentence
2. Passage retrieval instead of cutting pages at a fixed length
3. A set of 20 to 30 questions, half unanswerable, to measure wrong answers and unnecessary refusals separately

## Files

- [`research_assistant.ipynb`](./research_assistant.ipynb): the agent and its evaluation
- [`app.py`](./app.py): the same agent as a web app, with a daily limit and read-only memory
- [`step_limit_repro.py`](./step_limit_repro.py): minimal reproduction of finding 1

## Run the app

```
pip install -r requirements.txt
export GEMINI_API_KEY=...
python app.py
```
