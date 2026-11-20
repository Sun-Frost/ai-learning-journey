# =====================================================================
#  FIX-THE-BROKEN-MICROGRAD  (Week 1 challenge)
#  There are exactly 4 bugs. Each one is a single line.
#    - 3 bugs are inside the Value class (backward math)
#    - 1 bug is in the training loop at the bottom
#  Rules: docs / Google OK, no copying Karpathy's repo.
#  Tools: run gradcheck() -> it tells you WHICH operation is wrong.
#         then run train() -> the loss should go down smoothly.
# =====================================================================
import math
import random


class Value:
    def __init__(self, data, _children=(), _op=''):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')

        def _backward():
            self.grad += out.grad
            #was other.grad = out.grad 
            #the other.grad should be += not + so that it adds up
            #value and not replace it
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')

        def _backward():
            #was self.grad += other.grad * out.grad
            #is is not other.grad it is other.data since we multiply
            #data in other by the output's grad 
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __pow__(self, k):  # k is a plain number (int/float)
        out = Value(self.data ** k, (self,), f'**{k}')

        def _backward():
            self.grad += k * self.data ** (k - 1) * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), 'tanh')

        def _backward():
            #was self.grad += (1 - t) * out.grad
            #by formula, it is t squared not t 
            self.grad += (1 - t**2) * out.grad
        out._backward = _backward
        return out

    # helpers built from the ops above (these are fine)
    def __neg__(self): return self * -1
    def __sub__(self, other): return self + (-other)
    def __radd__(self, other): return self + other
    def __rmul__(self, other): return self * other

    def backward(self):
        topo, visited = [], set()

        def build(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)
        build(self)

        self.grad = 1.0
        for node in reversed(topo):
            node._backward()


# ----------------------------- the net (fine) -----------------------
class Neuron:
    def __init__(self, nin):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1, 1))

    def __call__(self, x):
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return act.tanh()

    def parameters(self):
        return self.w + [self.b]


class Layer:
    def __init__(self, nin, nout):
        self.neurons = [Neuron(nin) for _ in range(nout)]

    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]


class MLP:
    def __init__(self, nin, nouts):
        sz = [nin] + nouts
        self.layers = [Layer(sz[i], sz[i + 1]) for i in range(len(nouts))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for l in self.layers for p in l.parameters()]


# ----------------------------- gradcheck (fine) ---------------------
# Compares your backward() grads with a numerical estimate:
#   nudge the input by a tiny h, see how much the output moves.
def numerical_grad(f, x, h=1e-6):
    return (f(x + h) - f(x - h)) / (2 * h)

def gradcheck():
    tests = {
        "add  (a + a)":  lambda a: a + a,
        "mul  (a * 3)":  lambda a: a * 3,
        "mul  (a * a)":  lambda a: a * a,
        "pow  (a ** 3)": lambda a: a ** 3,
        "tanh (a.tanh)": lambda a: a.tanh(),
    }
    for name, f in tests.items():
        a = Value(0.7)
        out = f(a)
        out.backward()
        num = numerical_grad(lambda x: f(Value(x)).data, 0.7)
        ok = abs(a.grad - num) < 1e-4
        print(f"{'PASS' if ok else 'FAIL'}  {name:15s} yours={a.grad:+.4f}  expected={num:+.4f}")


# ----------------------------- training -----------------------------
def train(steps=40, lr=0.05):
    random.seed(1337)
    xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
    ys = [1.0, -1.0, -1.0, 1.0]
    model = MLP(3, [4, 4, 1])

    for step in range(steps):
        preds = [model(x) for x in xs]
        loss = sum((p - y) ** 2 for p, y in zip(preds, ys))

        #now before we do loss.backward(), we have to reset the grads to 0
        #bcz we have the grad using += so it adds up so during learning it starts 
        #learning from the wrong nbs
        for p in model.parameters():
            p.grad = 0.0
        loss.backward()

        for p in model.parameters():
            p.data -= lr * p.grad

        if step % 5 == 0:
            print(f"step {step:2d}  loss {loss.data:.4f}")
    print("final preds:", [round(model(x).data, 3) for x in xs])


if __name__ == "__main__":
    gradcheck()
    print()
    train()