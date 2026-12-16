# 04 · Mini-GPT on Arabic Wikipedia

A character-level GPT, following Karpathy's *Let's build GPT*, scaled down to fit a free Colab T4. It's trained on ~5M characters of Arabic Wikipedia. Notebook: [`mini_gpt_arabic.ipynb`](./mini_gpt_arabic.ipynb).

## Setup

- **Data:** 240 Arabic Wikipedia articles. I dropped rare characters (<100 uses, 0.067% of the text) and English letters/digits, which leaves a vocab of **69**.
- **Model:** 4 layers, 4 heads, n_embd 128, block_size 64, dropout 0.2, so **0.82M params** (Karpathy's is 10.8M on an A100).
- **Training:** AdamW, lr 3e-4, 5,000 steps, batch 32, about 4 min on a T4.
- **Init check:** the step-0 loss is 4.2268, close to ln(69) = 4.234, so the model starts out guessing evenly. That's a healthy init.

## Bigram vs GPT

| Model | Params | Train | Val |
|---|---|---|---|
| Bigram | 4,761 | 2.6708 | 2.7994 |
| GPT | 0.82M | 1.8124 | **2.1021** |

The GPT sees 64 letters back instead of 1, and val drops by **0.70**. Part of the train/val gap was there from step 500, before the model could memorize anything. That's because val is the last 10% of the text, so it's made of different articles. The gap growing near the end means memorizing is starting.

## Finding: stripping tashkeel helps more than expected

| Text | Vocab | Train | Val | Gap |
|---|---|---|---|---|
| With harakat | 69 | 1.8124 | 2.1021 | 0.29 |
| Stripped | 61 | 1.7823 | **1.9463** | 0.16 |

Harakat are only **0.935%** of the characters, yet val dropped by **0.156**. Suppose the whole gain came from not having to predict the harakat. Then each one would have had to cost ~18.6 nats, which is impossible: blind guessing among 69 letters is only 4.23. So stripping also made the *normal* letters easier to predict. Two likely reasons: every word has one spelling instead of two (محمّد / محمد), and more real letters fit in the 64-letter window. The train/val gap also halved. Harakat appear unevenly across articles (names, quotes, verses), so whatever the model learned about them didn't carry over to new articles.

**Tradeoff:** the stripped model can't write harakat, so it can't tell كَتَبَ (he wrote) from كُتُب (books).

*Caveat: one seed per run, so the direction is solid but the exact number isn't.*

## Samples (stripped model)

> للقيادة، هي الطبقة كتاب التي تلفزيون الذي في البحر وم يمثل عقد احتلال منذ السلطان المتحدة

What the samples show:
- **Real words and phrases:** الطبقة، السلطان، احتلال، كما أنه، التي يستخدم
- **Wikipedia-style topics:** Ottomans, Romans, states
- **Invented words that still look Arabic:** الثمتية، الأسلسليم
- **No meaning across sentences**
- "في عام" is always followed by a gap, because the years were removed along with the digits
