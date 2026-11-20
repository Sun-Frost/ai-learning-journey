# 01 · micrograd

A tiny autograd engine and neural net written from scratch in pure Python, following Karpathy's [micrograd lecture](https://www.youtube.com/watch?v=VMj-3S1tku0).

```bash
python micrograd.py            # gradient check + tanh vs ReLU training
python micrograd.py --seed 1   # the dead-ReLU case
```

## What's inside
- **`Value`**: a scalar that tracks its gradient. Supports `+ * ** tanh relu` and `backward()` (topological sort + chain rule)
- **`Neuron` / `Layer` / `MLP`**: a small net built on `Value`
- **`gradcheck()`**: compares each op's gradient with a numerical estimate

## Debugging challenge
4 one-line bugs were planted in the engine. I found them with the gradient checker and fixed them:

| where | bug | fix |
|---|---|---|
| `+` backward | `other.grad = out.grad` | `+=`: a value used twice gets gradient from both paths |
| `*` backward | `other.grad * out.grad` | `other.data * out.grad`: d(a·b)/da is b's value |
| `tanh` backward | `(1 - t)` | `(1 - t**2)`: d/dx tanh(x) = 1 − tanh²(x) |
| training loop | no grad reset | zero grads before `backward()`, otherwise they pile up across steps |

## tanh vs ReLU
Same MLP (3 → 4 → 4 → 1), same data, 40 steps, lr 0.05. Only the hidden activation changes.

| seed | tanh loss | ReLU loss |
|---|---|---|
| 1337 | 0.020 | **0.011** |
| 1 | **0.027** | 2.677 (stuck) |

**Dead ReLU:** with seed 1, every neuron in the 2nd hidden layer gets a negative input for 3 of the 4 examples, right from the random start. ReLU outputs 0 there and its gradient is 0, so those weights never update. The last neuron only sees zeros, so it outputs `tanh(bias)` = **0.326** for all 3 examples. tanh never has a zero slope, so it doesn't get stuck. Leaky ReLU (slope ~0.01 for negatives) is the usual fix.
