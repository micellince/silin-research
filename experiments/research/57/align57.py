"""An optional early constraint on both target encoders. No private goal is used."""

from binding57 import EYE, Bind, Future, Loop, np
from run57 import WARM, Input, World, launch, play

SEEDS = tuple(range(5801, 5865))
MODES = ("base", "brief", "shuffle", "always")
ROWS = np.arange(2)


class Aligned(Future):
    def __init__(self, seed, net, mode):
        if mode not in MODES:
            raise ValueError(mode)
        if net.steps or net.pending is not None or net.model.w.step:
            raise ValueError("install only at creation")
        super().__init__(seed, ("balance", "balance"))
        self.w.w[:] = net.model.w.w
        self.d.w[:] = net.model.d.w
        self.teacher[:] = net.model.teacher
        self.mode = mode
        self.stream = np.random.default_rng([57, seed, 25])
        self.reference = net.mask[:, ::3, 0].argmax(1)

    def targets(self, next_x, permutation):
        y = super().targets(next_x, permutation)
        if self.mode == "base" or self.mode != "always" and self.w.step >= WARM:
            return y
        observed = next_x[:, self.reference].T
        if self.mode == "shuffle":
            observed = observed[:, self.stream.permutation(len(next_x))]
        return 0.75 * y + 0.25 * EYE[observed]


def examine(agent):
    # A diagnostic end-of-window read. No information goes back to the policy.
    net = agent.network
    refs = net.model.reference
    rank = net.links[ROWS, :, refs].argmax(-1)
    return {
        "distinct": sum(int(len(set(x)) == 3) for x in rank),
        "quality": round(net.quality[ROWS, refs].mean() * 1000000),
    }


def initialize(seed, inp, env, modes=MODES):
    agents = {}
    for mode in modes:
        a = Loop(seed, env.obs, inp.focus[0], Bind("residual"))
        a.network.model = Aligned(seed, a.network, mode)
        agents[mode] = a
    for t, p in enumerate(inp.plan):
        sent = inp.emit(t, p)
        for a in agents.values():
            a.suggest(t + 1, inp.rank[t], override=p)
            a.execute(t + 1, sent)
        grid, results = inp.outcome(env, t, p, sent)
        digits = inp.bits(t, "note", *results)
        for a in agents.values():
            a.receive(t + 1, grid, inp.focus[t + 1], digits)
    return agents


def run(seed):
    from copy import deepcopy

    inp, env = Input(seed), World(seed)
    agents = initialize(seed, inp, env)
    for mode, a in agents.items():
        before = examine(a)
        for row in play(seed, inp, deepcopy(env), a, "note", mode):
            yield {
                **row,
                "initial_distinct": before["distinct"],
                "initial_quality": before["quality"],
                **examine(a),
            }


if __name__ == "__main__":
    launch(run, SEEDS, "align")
