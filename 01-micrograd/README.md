# 01 · micrograd
Week 1: a tiny autograd engine + neural net built from scratch, following Karpathy's lecture, with my own tweaks.

## Files
- `fix_the_broken_micrograd.py`: fix-the-broken challenge. 4 one-line bugs, my fixes + notes are in the comments
- `micrograd_relu.py`: added ReLU, trains the same MLP with tanh vs ReLU hidden layers
- `relu_vs_tanh_output.txt`: results for seed 1 and seed 1337

## The 4 bugs I fixed
1. **add:** `other.grad = out.grad` → `+=` so it adds up the value and doesn't replace it
2. **mul:** `other.grad * out.grad` → `other.data * out.grad`: we multiply the data in other by the output's grad, not other's grad
3. **tanh:** `(1 - t)` → `(1 - t**2)`: by formula it's t squared, not t
4. **training loop:** reset the grads to 0 before `loss.backward()`: grads use `+=` so they add up, and learning starts from the wrong numbers

## tanh vs ReLU
| seed | tanh final loss | ReLU final loss |
|---|---|---|
| 1337 | 0.0202 | 0.0114 |
| 1 | 0.0274 | 2.6771 (stuck) |

- ReLU: if act is negative → 0, if positive it stays the same
- with seed 1, act was negative for 3 of the 4 examples, so 3 preds were the same: 0.326
- a ReLU neuron is dead when its act is negative for every example. Its gradient is 0, so its weights can't be changed
- Leaky ReLU fixes it with a slope of 0.01 for negatives
