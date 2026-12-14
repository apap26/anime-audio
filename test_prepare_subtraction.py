import unittest
import numpy as np
from prepare_subtraction import subtract_audio


class SubtractionTests(unittest.TestCase):
    def test_null_test_and_exact_recovery(self):
        speech = np.array([[0.2,-0.3],[0.1,0.1],[0,0]],dtype='float32')
        music = np.array([[0.05,0.05],[0.02,-0.02],[0.1,0.1]],dtype='float32')
        np.testing.assert_array_equal(subtract_audio(speech,speech),np.zeros_like(speech))
        np.testing.assert_allclose(subtract_audio(speech+music,speech),music,atol=1e-7)

    def test_offset_does_not_wrap_signal(self):
        signal = np.array([[1,2],[3,4],[5,6]],dtype='float32')
        zero = np.zeros_like(signal)
        np.testing.assert_array_equal(subtract_audio(zero,signal,offset_samples=1),[[0,0],[-1,-2],[-3,-4]])
        np.testing.assert_array_equal(subtract_audio(zero,signal,offset_samples=-1),[[-3,-4],[-5,-6],[0,0]])

    def test_mismatched_lengths_are_not_silently_trimmed(self):
        with self.assertRaises(ValueError):
            subtract_audio(np.zeros((10,2)),np.zeros((9,2)))


if __name__=='__main__':
    unittest.main()
