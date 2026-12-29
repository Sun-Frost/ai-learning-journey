# 🔥 AI Learning Journey

**Modern AI, from first principles.** I'm building it all from scratch: backprop by hand, my own language models, and a GPT trained on Arabic. Every step runs on free tools and is documented in public.

`Nov 2026 →` · by [Farah Amer](https://github.com/Sun-Frost)

---

## 🗺️ The journey so far

| # | Focus | Deliverable | Status |
|---|---|---|---|
| 0 | Kickoff: LLMs & agents big picture, free toolkit setup | Toolkit ready, first paper logged | ✅ |
| 1 | Backprop from scratch (micrograd) | [`01-micrograd`](./01-micrograd) | ✅ |
| 2 | Language models v1 (bigram → MLP) | [`02-makemore`](./02-makemore): Arabic name generator | ✅ |
| 3 | Training deep nets (activations, BatchNorm) | [`03-training-deep-nets`](./03-training-deep-nets): "What breaks training" | ✅ |
| 4 | Build GPT from scratch | [`04-mini-gpt`](./04-mini-gpt): GPT on Arabic Wikipedia + the tashkeel twist | ✅ |
| 5 | Tokenizers (BPE from scratch) | [`05-tokenizer`](./05-tokenizer): own BPE + English vs MSA vs Lebanese study | ✅ |
| 6 | Agents: function calling + self-critique | [`agents/01-tiny-agent`](./agents/01-tiny-agent): hand-written agent loop + Reflexion-style critic | ✅ |
| 7 | Agent frameworks (smolagents) | [`agents/02-smolagents`](./agents/02-smolagents): tool-calling vs code-writing agents | ✅ |
| 8 | Verifiable agents | [`agents/03-research-assistant`](./agents/03-research-assistant): research assistant that proves every fact with a checked quote | ✅ |
| … | 👀 | more coming | |

## ✨ Highlights

- **Arabic, not just English.** Every model so far also gets an Arabic twist: Arabic names, Arabic BatchNorm, a GPT on Arabic Wikipedia.
- **Stripping tashkeel made my GPT better at the *other* letters too.** Harakat are under 1% of the text, yet removing them cut val loss by 0.156, more than the harakat alone could explain. [Details →](./04-mini-gpt)
- **Lebanese pays a token tax.** Per letter, Lebanese needs +13% tokens on GPT-4o's tokenizer and +22% on AraBERT vs MSA. My own BPE trained on MSA Wikipedia showed the same gap, so it comes straight from the training text. [Details →](./05-tokenizer)
- **An LLM critic fell for circular evidence.** My agent typed a guessed year into the calculator, then cited it as tool-backed, and the critic passed it. A 5-line code check caught what prompt rules couldn't. [Details →](./agents/01-tiny-agent)
- **Letting the agent write code halved the tokens, but only on chained steps.** Following a 6-stop route took 2 steps instead of 7. On independent steps, the simpler agent was cheaper. [Details →](./agents/02-smolagents)
- **An agent that must prove every fact.** Each claim needs an exact quote, verified by code against a page it really opened. Building it exposed a gap in a popular framework: its answer checks are skipped at the step limit. [Details →](./agents/03-research-assistant)
- **BatchNorm loses on English names and wins on Arabic.** It's the same model; the difference is 6× less data, so the batch noise turns into a regularizer. [Details →](./03-training-deep-nets)

## 📁 Structure

```
01-micrograd/           backprop & autograd engine from scratch
02-makemore/            character-level language models
03-training-deep-nets/  init, saturation, BatchNorm (+ Arabic twist)
04-mini-gpt/            GPT from scratch on Arabic Wikipedia (+ tashkeel twist)
05-tokenizer/           BPE from scratch + Arabic tokenization study
agents/01-tiny-agent/   agent loop with native function calling + self-critic
agents/02-smolagents/   smolagents: ToolCallingAgent vs CodeAgent
agents/03-research-assistant/  web research with an exact-quote check
```

## 📚 Resources (all free)

- [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html), Andrej Karpathy
- [CS336: Language Modeling from Scratch](https://cs336.stanford.edu/), Stanford
- [Building Effective Agents](https://www.anthropic.com/engineering/building-effective-agents), Anthropic
- [AI Agents Course](https://huggingface.co/agents-course), Hugging Face
- [Daily Papers](https://huggingface.co/papers), Hugging Face

**Compute:** Google Colab & Kaggle free GPUs

## 📄 Papers read

| # | Paper | Topic |
|---|---|---|
| 1 | [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629) | Agents |
| 2 | [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903) | Reasoning |
| 3 | [Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366) | Agents |

---

*Learning in public. Feel free to open an issue if you spot any mistake.*
