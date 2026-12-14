import unittest

import torch

from finetune_bandit_pilot import SOURCE, load_model
from stereo_bandit import initialize_stereo, joint_chunked_inference


class StereoBanditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        torch.manual_seed(19)
        cls.mono = load_model(SOURCE).eval()
        cls.stereo = initialize_stereo(SOURCE).eval()

    @torch.no_grad()
    def test_dual_mono_initialization_preserves_each_stem(self):
        audio = torch.randn(1, 1, 4800)*.03
        mono = self.mono({'mixture': {'audio': audio}})['estimates']
        stereo = self.stereo({'mixture': {'audio': audio.repeat(1, 2, 1)}})['estimates']
        for stem in mono:
            expected = mono[stem]['audio'].repeat(1, 2, 1)
            torch.testing.assert_close(stereo[stem]['audio'], expected, atol=2e-6, rtol=2e-4)

    @torch.no_grad()
    def test_right_channel_influences_left_estimate(self):
        audio = torch.randn(1, 2, 4800)*.03
        first = self.stereo({'mixture': {'audio': audio}})['estimates']['speech']['audio']
        changed = audio.clone()
        changed[:, 1] = torch.roll(changed[:, 1], 200, dims=-1)*2
        second = self.stereo({'mixture': {'audio': changed}})['estimates']['speech']['audio']
        self.assertGreater(float((first[:, 0]-second[:, 0]).abs().max()), 1e-5)
        self.assertEqual(first.shape, audio.shape)
        self.assertTrue(torch.isfinite(first).all())


class OverlapTests(unittest.TestCase):
    def test_exact_stereo_reconstruction_at_chunks_and_short_tails(self):
        class Identity:
            stems = ['speech']

            def __call__(self, batch):
                return {'estimates': {'speech': {'audio': batch['mixture']['audio']}}}

        for length in (1, 100, 101, 179, 180, 181, 250, 261):
            audio = torch.randn(2, length)
            result = joint_chunked_inference(Identity(), audio, fs=100, chunk_seconds=1,
                                            overlap_seconds=.2, device='cpu')['speech']
            torch.testing.assert_close(result, audio, atol=3e-7, rtol=1e-6)


if __name__ == '__main__':
    unittest.main()
