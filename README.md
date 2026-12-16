# 🔥 AI Learning Journey

**12 weeks to AI fluency.** I'm building modern AI from first principles: neural networks from scratch, my own GPT, AI agents, a reproduced research paper, and a shipped AI product. It's all done on free tools and documented in public.

`Nov 2026 → Feb 2027` · by [Farah Amer](https://github.com/Sun-Frost)

---

## 🗺️ Roadmap

| Week | Focus | Deliverable | Status |
|---|---|---|---|
| 0 | Kickoff: LLMs & agents big picture, free toolkit setup | Toolkit ready, first paper logged | ✅ |
| 1 | Backprop from scratch (micrograd) | [`01-micrograd`](./01-micrograd) | ✅ |
| 2 | Language models v1 (bigram → MLP) | [`02-makemore`](./02-makemore): Arabic name generator | ✅ |
| 3 | Training deep nets (activations, BatchNorm) | [`03-training-deep-nets`](./03-training-deep-nets): "What breaks training" | ✅ |
| 4 | Build GPT from scratch | [`04-mini-gpt`](./04-mini-gpt): Mini-GPT trained on Arabic text | ✅ |
| 5 | Tokenizers + Stanford CS336 | Arabic vs. English tokenization study | ⬜ |
| 6 | Agents fundamentals | First tool-calling agent | ⬜ |
| 7 | Agent frameworks, memory, error recovery | Research-assistant agent (HF Spaces) | ⬜ |
| 8 | Pick a paper to reproduce + scope a product | Reproduction plan | ⬜ |
| 9 | Reproduce the baseline | Results table | ⬜ |
| 10 | My twist on the paper | Write-up | ⬜ |
| 11 | Build the AI product | Live product | ⬜ |
| 12 | Launch + choose research directions | Launch + shortlist | ⬜ |

## 📁 Structure

```
01-micrograd/   backprop & autograd engine from scratch
02-makemore/    character-level language models
03-training-deep-nets/  init, saturation, BatchNorm (+ Arabic twist)
03-gpt/         transformer / GPT from scratch + tokenizer study
04-mini-gpt/    GPT from scratch on Arabic Wikipedia (+ tashkeel twist)
agents/         tool-calling agents, memory, error recovery
papers/         paper notes + reproduction
```

## 📚 Resources (all free)

- [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html), Andrej Karpathy
- [CS336: Language Modeling from Scratch](https://cs336.stanford.edu/), Stanford
- [Building Effective Agents](https://www.anthropic.com/engineering/building-effective-agents), Anthropic
- [AI Agents Course](https://huggingface.co/agents-course), Hugging Face
- [Daily Papers](https://huggingface.co/papers), Hugging Face

**Compute:** Google Colab & Kaggle free GPUs · **LLM APIs:** free tiers / local models

## 📄 Papers read

| # | Paper | Topic |
|---|---|---|
| 1 | [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629) | Agents |
| 2 | [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903) | Reasoning |

---

*Learning in public. Follow along, and feel free to open an issue if you spot a mistake.*
