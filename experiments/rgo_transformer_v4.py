"""H-RGO v4 fast adaptive geometric Transformer experiment (beginner-friendly prototype).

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
CHECK_EVERY = 25   # Initial check interval; v3 adapts it automatically.
FIB_STEPS = 2       # Small coarse/fine candidate search.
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


def combined_fibonacci_triangle_search(score, lo, hi, center=1.0, rounds=2):
    """Small two-stage candidate search using both Fibonacci and triangle scales.

    V4 caps candidate count to reduce extra model evaluations.
    """
    fib_a = [0, 1, 1, 2, 3, 5, 8]
    fib_b = [1, 2, 3, 5, 8, 13, 21]
    triangle_scales = [1.0, 1.0 / math.sqrt(2.0)]
    candidates = {float(center), 1.0}

    for seq in (fib_a, fib_b):
        denom = max(seq[-1], 1)
        for index in (0, 2, 4):
            ratio = seq[index] / denom
            signed = 2.0 * ratio - 1.0
            for scale in triangle_scales:
                alpha = center + signed * (hi-lo) * 0.5 * scale
                candidates.add(min(hi, max(lo, alpha)))

    best_alpha = min(candidates, key=score)
    fine_radius = (hi-lo) * 0.25 / math.sqrt(2.0)
    fine = {
        min(hi, max(lo, best_alpha-fine_radius)),
        min(hi, max(lo, best_alpha+fine_radius)),
    }
    for alpha in sorted(fine):
        score(alpha)
    return min(candidates | fine, key=score)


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
    """Adaptive H-RGO v3: Adam-style direction + low-overhead geometric search.

    Backpropagation and Adam moments still calculate the update direction.
    Fibonacci/triangle candidates only select a safe multiplier along it.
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
        self.next_check = 50
        self.check_interval = 50
        self.epsilon = 1e-6

    @torch.no_grad()
    def step(self, eval_loss, current_loss):
        self.t += 1
        raw_loss = float(current_loss)
        self.loss_ema = raw_loss if self.loss_ema is None else 0.9*self.loss_ema + 0.1*raw_loss
        dirs = []
        for i, p in enumerate(self.params):
            g = p.grad
            if g is None:
                dirs.append(None)
                continue
            self.m[i].mul_(0.9).add_(g, alpha=0.1)
            self.v[i].mul_(0.999).addcmul_(g, g, value=0.001)
            m_hat = self.m[i] / (1 - 0.9**self.t)
            v_hat = self.v[i] / (1 - 0.999**self.t)
            dirs.append(m_hat / (v_hat.sqrt() + 1e-8))

        should_search = False
        if self.t >= self.next_check:
            self.check_count += 1
            if self.checkpoint_ema is not None:
                gain = (self.checkpoint_ema - self.loss_ema) / max(abs(self.checkpoint_ema), 1e-8)
                should_search = (gain < PLATEAU_THRESHOLD) or (self.search_count == 0 and self.t >= 100 and self.t < STEPS)
            self.checkpoint_ema = self.loss_ema
            # If training is healthy, wait longer before checking again.
            self.check_interval = min(100, self.check_interval + 15) if not should_search else 25
            self.next_check = self.t + self.check_interval

        def apply(originals, multipliers):
            for i, (p, original, direction) in enumerate(zip(self.params, originals, dirs)):
                p.copy_(original)
                p.mul_(1 - LR*WD)
                if direction is not None:
                    p.add_(direction, alpha=-LR*multipliers.get(self.groups[i], 1.0))

        if not should_search:
            # Fast path: batch updates with PyTorch foreach operations.
            for group in ("attention", "feedforward", "shared"):
                indices = [i for i, label in enumerate(self.groups)
                           if label == group and dirs[i] is not None]
                if not indices:
                    continue
                group_params = [self.params[i] for i in indices]
                group_dirs = [dirs[i] for i in indices]
                torch._foreach_mul_(group_params, 1 - LR*WD)
                torch._foreach_add_(group_params, group_dirs, alpha=-LR)
            return

        # Save weights only when an actual search is triggered.
        originals = [p.detach().clone() for p in self.params]
        chosen = {"attention": 1.0, "feedforward": 1.0, "shared": 1.0}
        for group in ("attention", "feedforward"):
            apply(originals, chosen)
            baseline = float(eval_loss().item())
            center = self.last_alpha[group]
            radius = self.radius[group]
            lo, hi = max(0.60, center-radius), min(1.40, center+radius)

            # Cache candidate scores so duplicate trials cost no extra forward pass.
            score_cache = {}
            def score(alpha):
                alpha = float(alpha)
                if alpha in score_cache:
                    return score_cache[alpha]
                trial = dict(chosen)
                trial[group] = alpha
                apply(originals, trial)
                value = float(eval_loss().item())
                score_cache[alpha] = value
                self.search_count += 1
                return value

            proposed = combined_fibonacci_triangle_search(
                score, lo, hi, center=center, rounds=2
            )
            proposed_loss = score(proposed)
            if proposed_loss < baseline - self.epsilon:
                chosen[group] = proposed
                self.last_alpha[group] = proposed
                self.radius[group] = min(0.35, radius*1.20)
                self.accept_count += 1
            else:
                chosen[group] = 1.0
                self.last_alpha[group] = 1.0
                self.radius[group] = max(0.04, radius*0.70)
        apply(originals, chosen)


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
        # Clip unusually large gradients for all methods using the same limit.
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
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
