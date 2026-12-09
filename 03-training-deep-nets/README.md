# 03 · What breaks training

Following Karpathy's *makemore* Part 3 (activations, gradients, BatchNorm), using the same name-generating MLP as [`02-makemore`](../02-makemore): the last 3 characters → 10-D embeddings → 200 tanh neurons → next character (11,897 params). Every run uses the same seed and the same batches, so the change under test is the only difference.

## What breaks training

- **A confidently wrong start wastes steps.** With plain `randn` output weights, the step-0 loss is **26.0**, while knowing nothing costs 3.30. The net spends its first ~1,000 steps just squashing those scores (the hockey stick). Scaling `W2 × 0.01` and setting `b2 = 0` starts it at 3.31, and dev improves from **2.3040 → 2.1957** with the same number of steps.
- **Weights that are too big freeze tanh.** With `W1 × 5`, 93.7% of neurons sit stuck at ±1, where the gradient is ≈ 0, so they barely learn. That run has the worst dev loss (2.2514).
- **Weights that are too small make every neuron say the same thing.** With `W1 × 0.01`, nothing saturates, but every value is squeezed near 0 (dev 2.2218).
- **Kaiming init gets the spread right.** Scaling `W1` by (5/3)/√fan_in ≈ 0.30 spreads the values over −1…1 and gives the best dev loss (**2.1587**). Without the 5/3 gain (×0.18), only 3.3% saturate (dev 2.1647); the gain is built for deep stacks.
- **BatchNorm fixes saturation but isn't free.** It grades each neuron on the batch's curve, so saturation drops to ~4%. On a 1-layer English net, Kaiming already did that job, and BN's batch noise made dev slightly worse. On Arabic names (6× less data), that same noise stops the net from memorizing, and BN wins.

![first 1000 steps: old init vs fixed](plots/hockey_stick.png)

![tanh values at step 0 for 4 inits](plots/init_histograms.png)

## Results

**Fixing the output layer** (20k steps)

| init | step-0 loss | train | dev |
| --- | --- | --- | --- |
| old (`W2 × 1`) | 26.00 | 2.2923 | 2.3040 |
| fixed (`W2 × 0.01`, `b2 = 0`) | 3.31 | 2.1680 | 2.1957 |
| my change: `W2 × 0` | 3.30 | – | 2.1956 |

`W2 × 0` still learns, because its gradient = h × error, and h isn't 0. Zeroing `W1` would not work: every hidden neuron would be a clone forever.

**Hidden-layer init** (20k steps)

| W1 init | saturated at step 0 | train | dev |
| --- | --- | --- | --- |
| × 5 (too big) | 93.7% | 2.2283 | 2.2514 |
| × 0.01 (too small) | 0.0% | 2.2176 | 2.2218 |
| **Kaiming × 0.30** | 19.4% | **2.1342** | **2.1587** |
| Kaiming, no gain × 0.18 | 3.3% | 2.1442 | 2.1647 |

**BatchNorm, English vs Arabic** (own BatchNorm layer with running mean/std for test time, 20k steps)

| | English dev | Arabic train | Arabic dev | Arabic gap | Arabic saturated |
| --- | --- | --- | --- | --- | --- |
| Kaiming | **2.1726** | 2.1242 | 2.3368 | 0.2126 | 19.4% |
| Kaiming + BN | 2.1968 | 2.2004 | **2.3293** | **0.1288** | 3.1% |

On Arabic, BN raises train loss but shrinks the train/dev gap by ~40%, which makes it a *regularizer*. It helps exactly where the model was memorizing.

## Files

- [`training_deep_nets.ipynb`](./training_deep_nets.ipynb): step-0 loss fix, the break-it init experiment, histograms
- [`arabic_bn_twist.ipynb`](./arabic_bn_twist.ipynb): Kaiming vs Kaiming + BN on 6,206 Arabic names (vocab 35)
