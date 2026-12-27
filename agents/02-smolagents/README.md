# Agents · 02 · smolagents

The agent loop I wrote by hand in [`01-tiny-agent`](../01-tiny-agent), now with a framework: Hugging Face's **smolagents**, running on Gemini's free tier. Then a small comparison of its two agent types on the same questions.

## Notebook

- [`smolagents_first_agent.ipynb`](./smolagents_first_agent.ipynb): one tool → two tools → `CodeAgent` → same question for both agents → a task where each step depends on the last.

## The two agent types

| | `ToolCallingAgent` | `CodeAgent` |
|---|---|---|
| what the model writes | tool names + inputs | a small Python program that uses the tools |
| several actions in one step | yes, if they don't depend on each other | yes, even if they do (loops, variables) |
| who runs it | my code | my code |
| main risk | wrong tool or input | running AI-written code |

## Results

| task | agent | steps | input tokens | output tokens |
|---|---|---|---|---|
| ages of 3 universities (independent) | `ToolCallingAgent` | 3 | **3,934** | 125 |
| ages of 3 universities (independent) | `CodeAgent` | **2** | 4,571 | 267 |
| follow a bus route (chain of 6 lookups) | `ToolCallingAgent` | 7 | 9,304 | 141 |
| follow a bus route (chain of 6 lookups) | `CodeAgent` | **2** | **4,678** | 147 |

## What I found

- **Independent calls: `ToolCallingAgent` was cheaper.** It sent all 3 calculations in one step, so `CodeAgent` saved only one step, and its calls are heavier (about 2,200+ input tokens each vs 1,100+).
- **Chained calls: `CodeAgent` used about half the input tokens.** The other agent had to go back to the model after every stop, resending a longer history each time. `CodeAgent` wrote one `while` loop, and my notebook ran all 6 lookups in a single step.
- **Fewer steps didn't mean a cleaner answer.** `CodeAgent` listed `END` as a stop.
- **In smolagents, finishing is a tool call too.** The loop ends when the model calls `final_answer`, not when it replies in plain text like in my hand-written version.

## Limits

- One run per setup, on tiny tasks with one lite model (`gemini-3.5-flash-lite`), so this is a demo, not a benchmark.
- On the 3 ages, `ToolCallingAgent` also had a calculator tool. `CodeAgent` didn't need one, since it can do math in Python.
