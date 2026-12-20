# 05 · Tokenizer

My own BPE tokenizer from scratch, following Karpathy's *Let's build the GPT Tokenizer*, then a small study of how tokenizers treat Arabic: English vs MSA vs Lebanese.

## Notebooks

- [`05_bpe_step1.ipynb`](./05_bpe_step1.ipynb): BPE from scratch. Bytes → count pairs → merge loop → decode/encode, a round-trip test on English and Arabic, then the GPT-2 regex pre-split so merges never cross a chunk border.
- [`arabic_tokenization_study.ipynb`](./arabic_tokenization_study.ipynb): the same 5 sentences in English, MSA and Lebanese, counted with 5 tokenizers. cl100k (GPT-4), o200k (GPT-4o), AraBERT, and my BPE trained once on English and once on Arabic.

## The numbers

Same 5 meanings per language. Spaces aren't counted as letters.

| Tokenizer | Merges | EN tokens | MSA tokens | LEB tokens | MSA tok/letter | LEB tok/letter |
|---|---|---|---|---|---|---|
| cl100k | ~100k | 38 | 101 | 90 | 0.92 | 0.88 |
| o200k | ~200k | 37 | 43 | 45 | 0.39 | 0.44 |
| AraBERT | ~64k | 92 | **30** | 34 | 0.27 | 0.33 |
| myBPE (English) | 200 | 97 | 236 | 220 | 2.15 | 2.16 |
| myBPE (Arabic) | 300 | 181 | 74 | 76 | 0.67 | 0.75 |

## What I found

- **A tokenizer only compresses what it saw in training.** On Arabic, my English-trained BPE fired zero merges. The 236 MSA tokens are exactly one per byte: 106 Arabic characters × 2 bytes + 4 periods + 20 spaces = 236. The mirror image happened too: my Arabic-trained BPE on English gave exactly one token per byte (154 + 27 spaces = 181).
- **The training text matters more than the number of merges.** Trained on Arabic, the same code needed 74 tokens for MSA with only 300 merges. cl100k needs 101 with ~100k merges.
- **Lebanese pays a tax on every Arabic-aware tokenizer.** Per letter, Lebanese costs +13% on o200k, +22% on AraBERT, and +12% on my own Arabic BPE, which was trained on MSA Wikipedia. cl100k shows no gap only because it's ~1 token per letter, so it just follows the letter count (Lebanese is shorter: بدي vs أريد أن). The more a tokenizer specializes in Arabic, the bigger the gap.
- **BPE finds Arabic morphology from frequency alone.** The first merges glue the 2 bytes of the most common letters (ا, ل, ي). The 4th merge is ا + ل → **ال**. Then come prefixes right after a space (␣ال, ␣و, ␣ب, ␣ل, ␣ف), suffixes (ات, ية) and whole small words (␣في, ␣من). Lower down, merges start cutting through roots (تب from ك-ت-ب).

## Limits

- 5 sentences per language, so this is a demo, not evidence.
- The Arabic training text is the first 100k characters of Arabic Wikipedia, which is only a few articles. Some merges reflect the topics: ون only showed up inside إستونيا (Estonia).
- My "found it" check counts a piece if it appears anywhere inside a token, not only as a real prefix or suffix.
