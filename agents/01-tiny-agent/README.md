# Agents · 01 · Tiny agent

A tool-using agent on Gemini, written by hand with no framework. It uses **native function calling**: the model chooses a tool, my code runs it, the result goes back, and this repeats until it answers. Then a **Reflexion-style critic** checks the answer before it's returned.

## Notebook

- [`tiny_agent.ipynb`](./tiny_agent.ipynb): robust API calls (retry + model fallback) → 3 tools (calculator, current year, Wikipedia) → the agent loop → critic → 4 experiments.

## How it works

```
question ─→ model ─→ function call? ──yes──→ my code runs the tool ─→ result back ─┐
              ↑                                                                    │
              └────────────────────────────────────────────────────────────────────┘
                         no (plain text)
                               ↓
                 critic: code check, then LLM check
                     PASS → return · FAIL → note goes back, 1 retry
```

## Experiments

| question | what happened |
|---|---|
| capital of Lebanon | 0 tool calls, 1 API call: the model decided no tool was needed |
| 17×23 + 2¹⁰ | 1 tool call (the whole expression in one call), 2 API calls |
| years since University of Balamand was founded | `wikipedia` + `current_year` **in parallel**, then `calculator` → 38 → PASS |
| same, with Wikipedia removed | answer guessed from memory → critic **FAIL** → honest "could not verify" |

## What I found

- **When an agent loops, check the tool output first.** The first Wikipedia tool returned only the article summary, which had no founding date. The agent searched for 8 steps and never stopped. A system prompt rule didn't fix it; a better tool (full article, keyword search) fixed it in 2 steps.
- **An LLM critic fell for circular evidence.** With Wikipedia removed, the agent wrote `2026 - 1988` into the calculator and then cited 1988 as backed by a tool. The lite-model critic said PASS, even with strict prompt rules. A 5-line code check fixed it: every number in the answer must appear in a tool's **output**, not its input. If a check can be done in code, do it in code.
- **An honest failure needs to be allowed.** After a FAIL with no tool able to help, the agent made pointless calls until it hit max steps. One line ("if no tool can provide it, say what you couldn't verify") fixed it.
- **503 and 429 need different handling.** 503 = server busy → wait and retry with backoff. 429 = my free quota on that model is used up → switch model right away.

## Tiny agent vs. production agents

| | this tiny agent | production agents |
|---|---|---|
| loop | ~40 lines of python | a harness: the same loop plus permissions, memory and error handling |
| tools | 3 | dozens to hundreds, often connected through a standard protocol (MCP) |
| instructions | 3 sentences | long system prompts with rules and per-tool guidance |
| stopping & self-checking | patched in with prompts + a code check | mostly **trained into the model** (RL on many agent runs) |
| checks | code check + LLM critic | tests, linters and validators wherever possible, LLM judges for the rest |
| failures | retry + model fallback | the same, plus approvals for risky actions |

The skeleton is the same. The big difference is training: frontier models are trained to know when to stop, when a tool result is useless, and when to say "I couldn't verify". Here that all had to be added by hand.

## Limits

- Ran mostly on a lite model (the bigger ones hit the free-tier quota), so it's weaker at stopping and judging than a stronger model would be.
- The number check only covers digits. A wrong name or word would get past it to the LLM critic.
- 4 hand-picked questions, so this is a demo, not an evaluation.
