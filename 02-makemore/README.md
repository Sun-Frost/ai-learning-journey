# 02 · makemore: character-level name generator

Following Karpathy's *makemore* Parts 1–2, then retrained on **Arabic names in Arabic script**.

## What's in here

[`makemore_mlp.ipynb`](./makemore_mlp.ipynb):

1. **MLP** (Bengio 2003): the last 3 characters → a 2-D embedding each → 100 tanh neurons → softmax over the next character. 80/10/10 train/dev/test split by name
2. **Learning-rate sweep**: lr rising from 10⁻³ to 10⁰ across the steps. The loss floor sits around 10⁻¹, and it blows up past ~10⁻⁰·³, so lr = 0.1, with decay to 0.01 for the last third of training
3. **Arabic twist**: the same MLP trained on Arabic names, then 20 samples and the 2-D letter embeddings

Part 1 (bigram) for reference: counting → loss 2.4544, the same bigram as a one-layer neural net → 2.4653 (it lands where counting lands).

## English vs Arabic

Same model (block size 3, 2-D embeddings, 100 hidden), 30,000 steps, lr 0.1 → 0.01.

| | English | Arabic |
| --- | --- | --- |
| names | 32,033 | 6,206 |
| characters (incl. `.`) | 27 | 35 |
| training examples | 182,625 | 31,238 |
| params | 3,481 | 4,305 |
| random-guess loss (ln vocab) | 3.30 | 3.56 |
| **train / dev loss** | **2.3145 / 2.3130** | **2.4505 / 2.4658** |
| drop below random guessing | 0.98 | 1.09 |
| train/dev gap | 0.0015 | 0.015 |

### Why they differ

- **More letters to choose from.** 35 options instead of 27 raises the floor: random guessing already costs 3.56 instead of 3.30. Measured against that baseline, the Arabic model actually learned *more* (1.09 below random vs 0.98).
- **No short vowels.** Arabic names are written without most vowels, so each letter carries more information and is harder to predict. They're also shorter (≈5.3 letters).
- **~6× less data.** The 10× bigger train/dev gap is the first sign of memorizing. More names would help more than a bigger net.

## Arabic data

- Source: [shahwan42/arabic_names_with_gender](https://github.com/shahwan42/arabic_names_with_gender) (≈6,350 names, mostly popular in Egypt) + 55 Lebanese names it was missing
- Cleaning: removed diacritics, tatweel, tabs, invisible marks and punctuation; dropped multi-word entries; deduplicated → 6,151 + 55 = **6,206 names, 34 letters**
- The source uses Egyptian spelling (ه instead of ة, ى instead of final ي: ة appears only 12 times), so the Lebanese names follow the same convention

## What the Arabic model learned

Samples: `محامله · نميله · نام · تاب · افق · ميز · عبدولبو · ابوالماتال · المدؤلاطيه · ابواللجوبيعحاولازا`

- It picked up real name structure: the **ابوال** and **عبد** prefixes, **ال** after them, and the **ه** ending.
- It fails where a 3-letter window has to: it stops right after `ابوال`, or loses track inside a long compound and never ends the name.

**2-D embedding plot:** the long vowels and hamza carriers (ا أ و ي ؤ ئ ء) group together at the bottom, the Arabic version of the English vowel cluster. `.`, `ى` and `ة` sit far from everything else: they only ever appear at the end of a name, and `ة` is so rare that its embedding barely moved from its random start.
