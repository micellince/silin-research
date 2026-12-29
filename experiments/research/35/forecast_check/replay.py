"""Check the synthetic targets and predict B using a prefix-only dual ridge fit.

No experiment module is imported. PyTorch supplies the project's CPU random
numbers, frozen center, and float32 projection kernels. NumPy fits the model.
"""
from audit import ROOT, SEEDS, TARGET, histories, load_evidence, np, unpack
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def sign(x, threshold=.42):
    return (x > threshold).float() - (x < -threshold).float()


def unit(x):
    return torch.nn.functional.normalize(x, dim=-1)


def random_tensor(seed, *shape):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def frozen():
    center = torch.load(ROOT.parent / "30/results/projection.pt",
                        map_location="cpu", weights_only=True)["center"]
    with np.load(ROOT / "frozen.npz", allow_pickle=False) as facts, \
         np.load(ROOT / "transfer_cues/cache.npz", allow_pickle=False) as actions:
        raw = torch.from_numpy(np.vstack((facts["raw"], actions["raw"])))
    assert raw.shape == (352, 512)
    return unit(unit(raw - center))


class Wiring:
    def __init__(self, seed, vectors):
        self.z = sign(vectors @ random_tensor(seed + 33000, 4096, 512)[:1024].T)
        rng = np.random.default_rng(seed + 35507)
        levels = rng.permutation(np.linspace(-1, 1, 1024, dtype=np.float32))
        self.theta = .42 + .12 * torch.from_numpy(levels)
        self.decay = torch.tensor([.2, .5, .8, .94])[rng.permutation(1024) % 4]
        self.gain = torch.sqrt(1 - self.decay**2)
        self.bias = .055 * random_tensor(seed + 35061, 1024)
        links = np.array([rng.choice(1023, 12, replace=False) for _ in range(1024)])
        self.links = torch.from_numpy(links + (links >= np.arange(1024)[:, None]))
        self.polarity = torch.tensor(rng.choice([-1, 1], size=links.shape), dtype=torch.float32)
        self.matrix = random_tensor(seed + 35100, 1024, 256)
        self.ctx = np.random.default_rng(35513 + seed).permutation(1024)[768:]
        self.codes = sign(unit(sign(self.gain * self.z, self.theta)) @ self.matrix)

    def expanded(self, codes):
        return self.gain * sign(unit(codes) @ self.matrix.T, self.theta)

    def prior(self, state, questions):
        prev = sign(state, self.theta)
        recurrent = (prev[self.links] * self.polarity).sum(1) / np.sqrt(12.)
        x = self.z[questions]
        offset = self.decay * state + self.gain * (.32*x + .14*recurrent + self.bias)
        keys = x.clone()
        keys[..., 768:] *= prev[self.ctx]
        return offset, keys


def dual_ridge(keys, replies):
    """Recover all causal predictions without a 1024-by-1024 recursive update.

    G = K K' + lambda I = L L'.  The i-th row of strictly lower L times
    (L^-1 Y) uses only rows before i. This is equivalent to fitting on the
    previous i rows and predicting row i. Later tests use all 92 observations.
    """
    k = keys.astype(np.float64)
    k /= np.linalg.norm(k, axis=1, keepdims=True)
    x, q = k[:92], k[92:]
    lower = np.linalg.cholesky(x @ x.T + (3/17)*np.eye(92))
    rhs = np.linalg.solve(lower, replies.astype(float))
    past = np.tril(lower, k=-1) @ rhs
    probes = np.linalg.solve(lower, x @ q.T).T @ rhs
    drive = np.vstack((past, probes))
    scaled = 16 * drive / np.maximum(np.linalg.norm(drive, axis=1, keepdims=True), 1e-12)
    return scaled


def original_precision(keys, values):
    """For boundary cases only, repeat the single-precision recursive update."""
    k = unit(torch.from_numpy(keys))
    w, precision = torch.zeros(1024, 256), torch.eye(1024)
    for i in range(92):
        x = k[i:i+1]
        residual = values[i:i+1] - x @ w
        h = x @ precision
        gain = h / (3/17 + (x*h).sum())
        w.addcmul_(gain.T, residual)
        precision.addcmul_(gain.T, h, value=-1)
    return (16 * unit(k[212:] @ w)).numpy()


def check_one(c, story, targets, alt_targets, a, b, swapped, unknown, joint_unknown, history):
    # Actual transitions use only earlier observations, with a frozen suffix.
    m = torch.zeros(1024)
    keys, offsets = [], []
    for q, r in story:
        base, key = c.prior(m, q)
        offsets.append(base)
        keys.append(key)
        m = base + c.expanded(c.codes[r])
    tests = np.r_[TARGET, TARGET+60, TARGET+120, np.arange(180, 220)]
    suffix, test_keys = c.prior(m, tests)
    bases = torch.cat([torch.stack(offsets), suffix])
    raw_keys = torch.cat([torch.stack(keys), test_keys]).numpy()
    labels = np.r_[story[:, 1], np.tile(220+targets[TARGET], 3)]
    observed = c.codes[labels]
    np.testing.assert_array_equal(observed.numpy(), b[:, 4])
    # Same question, same prior, only the reply assignment changes.
    alternate = c.codes[np.tile(220+alt_targets[TARGET], 3)]
    assert torch.all(torch.any(observed[92:] != alternate, dim=1))
    counterfactual = sign(suffix[:120] + c.expanded(alternate), c.theta)
    np.testing.assert_array_equal(counterfactual.numpy(), swapped)
    np.testing.assert_array_equal(sign(bases[:212], c.theta).numpy(), a[:, 0])
    for j in range(1, 5):
        codes = torch.from_numpy(b[:, j]).float()
        out = sign(bases[:212] + c.expanded(codes), c.theta)
        np.testing.assert_array_equal(out.numpy(), a[:, j])
    # Refit before each incoming reply. Test the independent float64 solution
    # against saved float32 trits and measure near-threshold disagreements.
    scaled = dual_ridge(raw_keys, observed[:92].numpy())
    predicted = np.sign(scaled) * (abs(scaled) > .42)
    diff = predicted != np.vstack((b[:, 3], joint_unknown))
    margin = np.abs(np.abs(scaled) - .42)
    assert not diff[:212].any(), "B differs on a scored probe"
    if diff.any():
        single = original_precision(raw_keys, observed)
        np.testing.assert_array_equal(np.sign(single)*(abs(single) > .42), joint_unknown)
        assert np.all(margin[diff] < 1e-6)
        other = torch.from_numpy(predicted[212:]).float()
        alternative = sign(suffix[120:] + c.expanded(other), c.theta).numpy()
        n = np.count_nonzero(alternative != unknown[:, 3])
        net = (np.count_nonzero(alternative != unknown[:, 0])
               - np.count_nonzero(unknown[:, 3] != unknown[:, 0]))
        print("Zero-based history", history, "unknown question, B coordinate",
              np.argwhere(diff[212:]).tolist(), "recursive float32", single[diff[212:]].tolist(),
              "dual float64", scaled[diff].tolist(), "different A cells", n,
              "net change vs known", net)
    # No truth is defined for unknown probes. We can still check the forecasts.
    old = observed[:92]
    mean = sign(unit(old.mean(0)) * 16)
    controls = [torch.zeros(256), old[-1], mean, torch.from_numpy(joint_unknown).float()]
    for j, contents in enumerate(controls):
        out = sign(suffix[120:] + c.expanded(contents.expand(40, -1)), c.theta)
        np.testing.assert_array_equal(out.numpy(), unknown[:, j])
    return int(diff.sum()), float(margin[diff].max(initial=0.))


def main():
    stories, truth = histories()
    a, b, swapped, unknown, _ = load_evidence()
    with np.load(ROOT / "results/joint/evidence.npz", allow_pickle=False) as z:
        bits = np.moveaxis(z["B"][:, :, 4, :, :, :, -40:, :], 4, 0)
        joint_unknown = unpack(bits).reshape(60, 40, 256)
    vectors = frozen()
    count, worst = 0, 0.
    for s, seed in enumerate(SEEDS):
        circuit = Wiring(seed, vectors)
        for i in range(s*12, s*12+12):
            variants = truth[s, (i//4) % 3]
            errors, edge = check_one(circuit, stories[i], variants[i % 2], variants[1-i % 2],
                                     a[i], b[i], swapped[i], unknown[i], joint_unknown[i], i)
            count += errors
            worst = max(worst, edge)
    print("PASS A", a.size, "swapped", swapped.size, "unknown", unknown.size,
          "observed B", b[:, :, 4].size)
    print("Independent prefix ridge B differences", count, "of", b[:, :, 3].size + joint_unknown.size,
          "max distance to threshold", format(worst, ".6g"))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    main()
