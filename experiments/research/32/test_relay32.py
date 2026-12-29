"""Offline unit tests. Synthetic ternary tensors only, with no text or checkpoints."""
from io import BytesIO
import unittest

from relay32 import Head, t


MODES = ('direct', 'continuous', 'random', 'ternary')
CASES = [(mode, False) for mode in MODES] + [('ternary', True)]
SEEDS = (19, 71)
WIDTH = 144


class RelayTests(unittest.TestCase):
    def setUp(self):
        gen = t.Generator().manual_seed(3926)
        self.a = t.randint(-1, 2, (2, 7, 81), generator=gen).float()
        self.keys = t.randint(-1, 2, (2, 7, 5, 225), generator=gen).float()

    def same(self, a, b):
        t.testing.assert_close(a, b, rtol=0, atol=1e-6)

    def ternary(self, vec):
        self.assertTrue(((vec == -1) | (vec == 0) | (vec == 1)).all().item())

    @t.no_grad()
    def test_shape_symbols_and_repeatability(self):
        a, keys = self.a.clone(), self.keys.clone()
        for mode, feedback in CASES:
            with self.subTest(mode=mode, feedback=feedback):
                model = Head(mode, seeds=SEEDS, width=WIDTH).eval()
                y = model(a, keys, feedback=feedback)
                self.assertEqual(y['b'].shape, (2, 7, 81 if mode == 'direct' else WIDTH))
                self.assertEqual(y['q'].shape, (2, 7, 225))
                self.assertEqual(y['scores'].shape, (2, 7, 5))
                if mode == 'direct':
                    self.same(y['b'], self.a)
                if mode != 'continuous':
                    self.ternary(y['b'])
                self.ternary(y['q'])
                # An unrelated call must not leave history in the readout.
                model(-a, -keys, feedback=feedback)
                repeat = model(a, keys, feedback=feedback)
                for name in ('b', 'q', 'scores'):
                    self.assertTrue(t.isfinite(y[name]).all().item())
                    self.assertTrue(t.equal(y[name], repeat[name]))
                self.assertTrue(t.equal(a, self.a))
                self.assertTrue(t.equal(keys, self.keys))

    @t.no_grad()
    def test_candidate_order_and_ties(self):
        # Swapping the two options must swap their scores, with no slot bias.
        for mode, feedback in CASES:
            with self.subTest(mode=mode, feedback=feedback):
                model = Head(mode, seeds=SEEDS, width=WIDTH).eval()
                keys = self.keys[:, :, :2]
                y = model(self.a, keys, feedback=feedback)
                rev = model(self.a, keys.flip(2), feedback=feedback)
                self.same(y['scores'].flip(2), rev['scores'])
                for name in ('b', 'q'):
                    self.same(y[name], rev[name])
                twins = keys[:, :, :1].expand_as(keys)
                tie = model.choose(self.a, twins, feedback=feedback)
                self.same(tie['scores'][:, :, 0], tie['scores'][:, :, 1])
                self.assertTrue((tie['choice'] == -1).all().item())

    @t.no_grad()
    def test_isolated_people_and_questions(self):
        # Only person 0, question 3 changes. This also tests feedback isolation.
        mask = t.ones(2, 7, dtype=t.bool)
        mask[0, 3] = False
        a, keys = self.a.clone(), self.keys.clone()
        a[0, 3].neg_()
        keys[0, 3].neg_()
        for mode, feedback in CASES:
            with self.subTest(mode=mode, feedback=feedback):
                model = Head(mode, seeds=SEEDS, width=WIDTH).eval()
                old = model(self.a, self.keys, feedback=feedback)
                changed = model(a, keys, feedback=feedback)
                for name in ('b', 'q', 'scores'):
                    self.same(old[name][mask], changed[name][mask])

    @t.no_grad()
    def test_initial_projection_depends_on_a_alone(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                model = Head(mode, seeds=SEEDS, width=WIDTH).eval()
                y = model(self.a, self.keys)
                changed_keys = model(self.a, -self.keys)
                self.same(y['b'], changed_keys['b'])
                self.assertFalse(t.equal(y['b'], model(-self.a, self.keys)['b']))

    @t.no_grad()
    def test_feedback_and_choices(self):
        model = Head('ternary', seeds=SEEDS, width=WIDTH).eval()
        initial = model(self.a, self.keys)
        result = model.choose(self.a, self.keys, feedback=True)
        for name in ('b', 'q', 'scores'):
            self.same(initial[name], result[name + '0'])
        self.ternary(result['f'])
        # An independent reconstruction of the expected one-step feedback.
        votes = (initial['scores'].softmax(-1).unsqueeze(-1) * self.keys).sum(2)
        residual = votes - initial['q']
        f = (residual > .42).float() - (residual < -.42).float()
        self.same(result['f'], f)
        correction = .35 * t.bmm(f, model.decision.w.mT)
        expected_b = model.relay(self.a, correction)
        self.same(result['b'], expected_b)
        self.assertFalse(t.equal(initial['b'], result['b']))
        q, scores = model.decision(expected_b, self.keys)
        self.same(result['q'], q)
        self.same(result['scores'], scores)
        best, ids = scores.sort(descending=True)
        expected = t.where(best[..., 0] - best[..., 1] > 1e-6, ids[..., 0], -1)
        self.same(result['choice'], expected)

    @t.no_grad()
    def test_matched_initialization_and_other_widths(self):
        for width in (36, 81, WIDTH, 225):
            with self.subTest(width=width):
                models = [Head(m, seeds=SEEDS, width=width).eval()
                          for m in ('continuous', 'random', 'ternary')]
                continuous, frozen, learned = models
                self.assertFalse(frozen.relay.w.requires_grad)
                self.assertTrue(learned.relay.w.requires_grad)
                for other in (continuous, frozen):
                    self.same(learned.relay.w, other.relay.w)
                    self.same(learned.decision.w, other.decision.w)
                y = learned(self.a, self.keys)
                self.assertEqual(y['b'].size(-1), width)
                self.assertEqual(y['q'].size(-1), 225)
                self.same(y['scores'], frozen(self.a, self.keys)['scores'])

    def test_trainable_paths(self):
        counts = {}
        for mode in MODES:
            with self.subTest(mode=mode):
                model = Head(mode, seeds=SEEDS, width=WIDTH).train()
                params = {n: p for n, p in model.named_parameters() if p.requires_grad}
                counts[mode] = sum(p.numel() for p in params.values())
                # Backpropagation only. No optimizer or data-dependent training.
                out = model(self.a, self.keys)
                self.ternary(out['q'])
                if mode != 'continuous':
                    self.ternary(out['b'])
                (out['scores'][..., 0] - out['scores'][..., 1]).sum().backward()
                self.assertTrue(params)
                for name, p in params.items():
                    self.assertIsNotNone(p.grad, name)
                    self.assertTrue(t.isfinite(p.grad).all().item(), name)
                    self.assertGreater(p.grad.count_nonzero().item(), 0, name)
        self.assertEqual(counts['continuous'], counts['ternary'])
        self.assertLess(counts['random'], counts['ternary'])

    @t.no_grad()
    def test_round_trip_including_fixed_projection(self):
        for mode, feedback in CASES:
            with self.subTest(mode=mode, feedback=feedback):
                source = Head(mode, seeds=SEEDS, width=WIDTH).eval()
                target = Head(mode, seeds=(509, 997), width=WIDTH).eval()
                data = BytesIO()
                t.save(source.state_dict(), data)
                data.seek(0)
                target.load_state_dict(t.load(data, weights_only=True, map_location='cpu'))
                x = source(self.a, self.keys, feedback=feedback)
                y = target(self.a, self.keys, feedback=feedback)
                for name in ('b', 'q', 'scores'):
                    self.same(x[name], y[name])


if __name__ == '__main__':
    unittest.main(verbosity=2)
