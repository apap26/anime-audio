import unittest
import numpy as np
import torch

from finetune_bandit_v2 import linear_mix, audio_loss, spectral_loss, fade


class FineTuneV2Tests(unittest.TestCase):
    def test_pure_music_target_is_identity_and_speech_silent(self):
        music = np.sin(np.arange(48000)/10).astype('float32')
        speech, target, mixture, gains = linear_mix(np.zeros_like(music),music,0,True)
        np.testing.assert_array_equal(target,mixture)
        np.testing.assert_array_equal(speech,np.zeros_like(music))
        self.assertAlmostEqual(float(np.sqrt(np.mean(target*target))),0.04,places=5)

    def test_silent_speech_target_has_finite_differentiable_loss(self):
        pred = {'speech':torch.full((1,1,8000),0.001,requires_grad=True),
                'music':torch.full((1,1,8000),0.03,requires_grad=True)}
        targets = {'speech':torch.zeros((1,1,8000)),'music':torch.full((1,1,8000),0.04)}
        loss = audio_loss(pred,targets)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(pred['speech'].grad).all())
        self.assertGreater(float(pred['speech'].grad.abs().sum()),0)

    def test_spectral_loss_is_zero_at_target_and_has_finite_gradient(self):
        target = (torch.sin(torch.arange(16000)/10)*0.04)[None,None,:]
        self.assertAlmostEqual(float(spectral_loss(target,target)),0,places=6)
        pred = (target*0.8).detach().requires_grad_(True)
        loss = spectral_loss(pred,target)
        loss.backward()
        self.assertGreater(float(loss),0)
        self.assertTrue(torch.isfinite(pred.grad).all())

    def test_fade_does_not_change_middle_of_original_speech(self):
        original = np.ones(48000,dtype='float32')
        edited = fade(original)
        self.assertEqual(edited[0],0)
        self.assertEqual(edited[-1],0)
        np.testing.assert_array_equal(edited[240:-240],original[240:-240])


if __name__=='__main__':
    unittest.main()
