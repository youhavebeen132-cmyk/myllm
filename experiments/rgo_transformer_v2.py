"""Adaptive RGO-aware Transformer experiment (beginner-friendly prototype).

Compares:
  1) Standard Transformer + AdamW
  2) Geometric-residual Transformer + AdamW
  3) Geometric-residual Transformer + adaptive, probe-tested H-RGO

This is a tiny character-level research test, NOT a production LLM benchmark.
"""
import copy, math, time, statistics
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BLOCK = 32
BATCH = 8
STEPS = 100
LR = 3e-4
WD = 0.01
CHECK_EVERY = 25   # Check whether progress is slowing every 25 steps.
FIB_STEPS = 2       # Keep each search inexpensive.
PLATEAU_THRESHOLD = 0.005  # Search only if loss improves by less than 0.5%.
SEEDS = [11, 22, 33]


def seed_all(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def fibonacci(n):
    a, b = 0, 1
    out = [a, b]
    for _ in range(n):
        a, b = b, a + b
        out.append(b)
    return out


def fib_search(score, lo=0.75, hi=1.25, rounds=FIB_STEPS):
    """Find a low-loss multiplier using Fibonacci interval narrowing."""
    fib = fibonacci(rounds + 2)
    n = rounds + 2
    x1 = lo + fib[n-2] / fib[n] * (hi-lo)
    x2 = lo + fib[n-1] / fib[n] * (hi-lo)
    y1, y2 = score(x1), score(x2)
    candidates = [(1.0, score(1.0)), (x1, y1), (x2, y2)]
    for k in range(1, rounds + 1):
        rem = n-k
        if y1 > y2:
            lo, x1, y1 = x1, x2, y2
            x2 = lo + fib[rem-1] / fib[rem] * (hi-lo)
            y2 = score(x2); candidates.append((x2, y2))
        else:
            hi, x2, y2 = x2, x1, y1
            x1 = lo + fib[rem-2] / fib[rem] * (hi-lo)
            y1 = score(x1); candidates.append((x1, y1))
    return min(candidates, key=lambda z:z[1])[0]

def recursive_triangle_scales(levels, start_level=0):
    """Return length scales created by repeated 45-degree angle bisection.

    Each bisection reduces a child triangle's leg by 1/sqrt(2).
    The second triangle set starts one level deeper, giving a staggered scale set.
    """
    return [(1.0 / math.sqrt(2.0)) ** (level + start_level)
            for level in range(levels + 1)]


def combined_fibonacci_triangle_search(score, lo, hi, rounds=FIB_STEPS):
    """Search using two Fibonacci sequences and two recursive-triangle scale sets.

    Fibonacci set A starts (0, 1); set B starts (1, 2).
    Triangle set A starts at level 0; set B starts at level 1.
    All four sets are combined into one candidate pool. The lowest-loss
    candidate wins, with alpha=1 included as the safe baseline.
    """
    fib_sets = [
        fibonacci(rounds + 3),
        fibonacci(rounds + 3),  # second set is shifted below using its own seed
    ]
    # Build the second Fibonacci sequence with starting values 1 and 2.
    a, b = 1, 2
    fib_b = [a, b]
    for _ in range(rounds + 2):
        a, b = b, a + b
        fib_b.append(a)
    fib_sets[1] = fib_b

    triangle_sets = [
        recursive_triangle_scales(rounds + 1, start_level=0),
        recursive_triangle_scales(rounds + 1, start_level=1),
    ]

    candidates = {1.0}
    for fib_values in fib_sets:
        denominator = max(fib_values[-1], 1)
        ratios = [value / denominator for value in fib_values[:-1]]
        for scales in triangle_sets:
            for ratio in ratios:
                # Map each Fibonacci ratio to a signed offset, then shrink it
                # according to a recursive-triangle scale.
                offset = (2.0 * ratio - 1.0) * (hi - lo) / 2.0
                for scale in scales:
                    alpha = min(hi, max(lo, 1.0 + offset * scale))
                    candidates.add(alpha)

    scored = [(alpha, score(alpha)) for alpha in sorted(candidates)]
    return min(scored, key=lambda item: item[1])[0]


class StandardBlock(nn.Module):
    def __init__(self, width=32, heads=4):
        super().__init__()
        self.n1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, dropout=0.0, batch_first=True)
        self.n2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 64), nn.GELU(), nn.Linear(64, width))
    def forward(self, x, mask):
        q = self.n1(x)
        a, _ = self.attn(q, q, q, attn_mask=mask, need_weights=False)
        x = x + a
        x = x + self.ff(self.n2(x))
        return x


class GeometricBlock(nn.Module):
    """Transformer block with trainable gates on both residual branches.

    Gates start near 0.88 (sigmoid(2)). This preserves most of the usual
    residual signal at initialization while allowing the network to learn how
    much attention and feed-forward information to mix into the residual stream.
    H-RGO can tune the update size for these gates and all other weights.
    """
    def __init__(self, width=32, heads=4):
        super().__init__()
        self.n1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, dropout=0.0, batch_first=True)
        self.n2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 64), nn.GELU(), nn.Linear(64, width))
        self.attn_gate = nn.Parameter(torch.tensor(2.0))
        self.ff_gate = nn.Parameter(torch.tensor(2.0))
    def forward(self, x, mask):
        q = self.n1(x)
        a, _ = self.attn(q, q, q, attn_mask=mask, need_weights=False)
        x = x + torch.sigmoid(self.attn_gate) * a
        x = x + torch.sigmoid(self.ff_gate) * self.ff(self.n2(x))
        return x


class CharTransformer(nn.Module):
    def __init__(self, vocab, geometric=False):
        super().__init__()
        width = 32
        self.tok = nn.Embedding(vocab, width)
        self.pos = nn.Embedding(BLOCK, width)
        block = GeometricBlock if geometric else StandardBlock
        self.blocks = nn.ModuleList([block(width, 4)])
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocab)
    def forward(self, ids):
        b, t = ids.shape
        p = torch.arange(t, device=ids.device)
        x = self.tok(ids) + self.pos(p)[None, :, :]
        # True entries hide future positions (causal language modelling).
        mask = torch.triu(torch.ones(t, t, device=ids.device, dtype=torch.bool), diagonal=1)
        for block in self.blocks: x = block(x, mask)
        return self.head(self.norm(x))


def dataset():
    text = ("the quick brown fox jumps over the lazy dog. "
            "machine learning finds patterns in data. "
            "a language model predicts the next character. "
            "recursive triangles divide a shape into smaller shapes. "
            "the fibonacci sequence adds the previous two numbers. ") * 500
    alphabet = sorted(set(text)); mapping = {c:i for i,c in enumerate(alphabet)}
    ids = torch.tensor([mapping[c] for c in text], dtype=torch.long)
    cut = int(.9*len(ids))
    return len(alphabet), ids[:cut], ids[cut:]


def batches(data, count, seed):
    g = torch.Generator().manual_seed(seed); out=[]
    for _ in range(count):
        starts = torch.randint(0, len(data)-BLOCK-1, (BATCH,), generator=g).tolist()
        x = torch.stack([data[s:s+BLOCK] for s in starts]).to(DEVICE)
        y = torch.stack([data[s+1:s+BLOCK+1] for s in starts]).to(DEVICE)
        out.append((x,y))
    return out


def loss_fn(model, x, y):
    z = model(x)
    return F.cross_entropy(z.reshape(-1,z.size(-1)), y.reshape(-1))


class AdaptiveHROGOptimizer:
    """Adaptive, probe-tested H-RGO with separate attention/FFN step multipliers.

    Gradients still provide the update direction. Fibonacci search only chooses
    a multiplier for that direction; it does not replace backpropagation.
    """
    def __init__(self, model):
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        self.names = [n for n, _ in named]
        self.params = [p for _, p in named]
        self.groups = []
        for name in self.names:
            if ".attn." in name or "attn_gate" in name:
                self.groups.append("attention")
            elif ".ff." in name or "ff_gate" in name:
                self.groups.append("feedforward")
            else:
                self.groups.append("shared")
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.t = 0
        self.search_count = 0
        self.check_count = 0
        self.accept_count = 0
        self.last_alpha = {"attention": 1.0, "feedforward": 1.0}
        self.radius = {"attention": 0.20, "feedforward": 0.20}
        self.loss_ema = None
        self.checkpoint_ema = None
        self.epsilon = 1e-6

    @torch.no_grad()
    def step(self, eval_loss, current_loss):
        self.t += 1
        raw_loss = float(current_loss)
        self.loss_ema = raw_loss if self.loss_ema is None else 0.9 * self.loss_ema + 0.1 * raw_loss

        dirs = []
        for i, p in enumerate(self.params):
            g = p.grad
            if g is None:
                dirs.append(None)
                continue
            self.m[i].mul_(0.9).add_(g, alpha=0.1)
            self.v[i].mul_(0.999).addcmul_(g, g, value=0.001)
            m_hat = self.m[i] / (1 - 0.9 ** self.t)
            v_hat = self.v[i] / (1 - 0.999 ** self.t)
            dirs.append(m_hat / (v_hat.sqrt() + 1e-8))

        def apply_from(originals, multipliers):
            for i, (p, original, direction) in enumerate(zip(self.params, originals, dirs)):
                p.copy_(original)
                p.mul_(1 - LR * WD)
                if direction is not None:
                    group = self.groups[i]
                    alpha = multipliers.get(group, 1.0)
                    p.add_(direction, alpha=-LR * alpha)

        should_search = False
        if self.t % CHECK_EVERY == 0:
            self.check_count += 1
            if self.checkpoint_ema is not None:
                gain = (self.checkpoint_ema - self.loss_ema) / max(abs(self.checkpoint_ema), 1e-8)
                should_search = gain < PLATEAU_THRESHOLD
            self.checkpoint_ema = self.loss_ema

        if not should_search:
            # Fast path: update directly without cloning parameter snapshots.
            for p, direction in zip(self.params, dirs):
                p.mul_(1 - LR * WD)
                if direction is not None:
                    p.add_(direction, alpha=-LR)
            return

        # Snapshot weights only when a search is actually needed.
        originals = [p.detach().clone() for p in self.params]

        # Start from the same weights and compare every candidate on one fixed
        # probe batch. This avoids comparing candidates on changing minibatches.
        chosen = {"attention": 1.0, "feedforward": 1.0, "shared": 1.0}
        for group in ("attention", "feedforward"):
            apply_from(originals, chosen)
            baseline = float(eval_loss().item())
            center = self.last_alpha[group]
            radius = self.radius[group]
            lo, hi = max(0.50, center - radius), min(1.50, center + radius)

            def score(alpha):
                trial = dict(chosen)
                trial[group] = alpha
                apply_from(originals, trial)
                self.search_count += 1
                return float(eval_loss().item())

            proposed = combined_fibonacci_triangle_search(score, lo=lo, hi=hi, rounds=FIB_STEPS)
            proposed_loss = score(proposed)
            # Only retain a searched multiplier if it beats the ordinary
            # alpha=1 update by more than a tiny numerical tolerance.
            if proposed_loss < baseline - self.epsilon:
                chosen[group] = proposed
                self.last_alpha[group] = proposed
                self.radius[group] = min(0.40, radius * 1.25)
                self.accept_count += 1
            else:
                chosen[group] = 1.0
                self.last_alpha[group] = 1.0
                self.radius[group] = max(0.05, radius * 0.70)

        apply_from(originals, chosen)


def run(kind, vocab, train, val, initial):
    geometric = kind != 'standard_adamw'
    model = CharTransformer(vocab, geometric=geometric).to(DEVICE)
    model.load_state_dict(copy.deepcopy(initial))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD) if kind != 'geometric_hrgo' else AdaptiveHROGOptimizer(model)
    if DEVICE.type=='cuda': torch.cuda.synchronize()
    start=time.perf_counter(); seen=0
    for step,(x,y) in enumerate(train,1):
        model.train(); model.zero_grad(set_to_none=True)
        loss=loss_fn(model,x,y); loss.backward()
        if kind == 'geometric_hrgo':
            # Use one fixed training probe for all candidate comparisons.
            probe_x, probe_y = train[0]
            def evaluate():
                model.eval()
                with torch.no_grad(): v=loss_fn(model,probe_x,probe_y)
                model.train(); return v
            opt.step(evaluate, loss.detach().item())
        else: opt.step()
        seen += BATCH*BLOCK
    if DEVICE.type=='cuda': torch.cuda.synchronize()
    seconds=time.perf_counter()-start
    model.eval(); total=0
    with torch.no_grad():
        for x,y in val: total += float(loss_fn(model,x,y).item())
    return {'method':kind,'seconds':seconds,'val_loss':total/len(val),
            'tokens_per_sec':seen/seconds,'search_evaluations':getattr(opt,'search_count',0),
            'search_checks':getattr(opt,'check_count',0),
            'accepted_searches':getattr(opt,'accept_count',0)}


def main():
    global STEPS

    # Benchmark Set 1: short run. This checks startup speed and early learning.
    # Benchmark Set 2: longer run. This checks whether the result holds over
    # more optimizer updates instead of only looking good in a short test.
    benchmark_sets = [
        {"name": "SET 1 - SHORT", "steps": 100},
        {"name": "SET 2 - LONG", "steps": 300},
    ]

    vocab, tr, va = dataset()
    methods = ('standard_adamw', 'geometric_adamw', 'geometric_hrgo')

    for suite in benchmark_sets:
        STEPS = suite["steps"]
        print(f"\\n{'=' * 72}\\n{suite['name']} | steps={STEPS} | device={DEVICE}\\n{'=' * 72}", flush=True)
        suite_results = []

        for seed in SEEDS:
            seed_all(seed)
            train = batches(tr, STEPS, seed + 100)
            valid = batches(va, 12, seed + 200)

            # Give all three methods the same starting weights for this seed.
            seed_all(seed + 300)
            template = CharTransformer(vocab, geometric=False).to(DEVICE)
            base = copy.deepcopy(template.state_dict())
            del template

            # The geometric model has two extra gates. Copy every matching
            # shared tensor so architecture comparisons start fairly.
            seed_all(seed + 300)
            geo_template = CharTransformer(vocab, geometric=True).to(DEVICE)
            geo_state = geo_template.state_dict()
            for key, value in base.items():
                if key in geo_state and geo_state[key].shape == value.shape:
                    geo_state[key].copy_(value)
            geo_base = copy.deepcopy(geo_state)
            del geo_template

            for kind in methods:
                initial = base if kind == 'standard_adamw' else geo_base
                result = run(kind, vocab, train, valid, initial)
                result['seed'] = seed
                result['benchmark_set'] = suite["name"]
                suite_results.append(result)
                print(
                    f"seed={seed} {kind:18s} "
                    f"time={result['seconds']:.3f}s "
                    f"val={result['val_loss']:.5f} "
                    f"tok/s={result['tokens_per_sec']:.0f} "
                    f"searches={result['search_evaluations']} "
                    f"accepted={result['accepted_searches']} "
                    f"checks={result['search_checks']}",
                    flush=True
                )

        print(f"\\n{suite['name']} AVERAGES ACROSS SEEDS")
        for kind in methods:
            rows = [row for row in suite_results if row['method'] == kind]
            print(
                f"{kind:18s} "
                f"time={statistics.mean(r['seconds'] for r in rows):.3f}s "
                f"val={statistics.mean(r['val_loss'] for r in rows):.5f} "
                f"tok/s={statistics.mean(r['tokens_per_sec'] for r in rows):.0f} "
                f"searches={statistics.mean(r['search_evaluations'] for r in rows):.1f} "
                f"accepted={statistics.mean(r['accepted_searches'] for r in rows):.1f} "
                f"checks={statistics.mean(r['search_checks'] for r in rows):.1f}"
            )

        # Compare H-RGO with geometric AdamW to isolate optimizer changes.
        avg = {
            kind: statistics.mean(
                r['seconds'] for r in suite_results if r['method'] == kind
            )
            for kind in methods
        }
        hro_vs_adam = (avg['geometric_hrgo'] / avg['geometric_adamw'] - 1.0) * 100.0
        print(f"\\nH-RGO time difference vs geometric AdamW: {hro_vs_adam:+.2f}%")
        print(
            "Interpretation: geometric_adamw vs geometric_hrgo isolates the "
            "optimizer; standard_adamw vs geometric_adamw compares the residual-gate architecture."
        )

    print("\\nIMPORTANT: These are two benchmark sets on the same small synthetic character dataset.")
    print("Set 1 measures short-run behavior; Set 2 measures longer-run behavior.")
    print("They are not a real-world LLM benchmark and do not establish LLM-scale speed or quality gains.")
    print("H-RGO combines two Fibonacci sequences and two recursive-triangle scale sets into one candidate search.")


if __name__=='__main__': main()

# Benchmark runner: invoked by .github/workflows/rgo-benchmark.yml
