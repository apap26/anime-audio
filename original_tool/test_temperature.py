"""Regression: NVIDIA drivers can report fractional temperatures."""
import contextlib
import io
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import mdx_engine
import finetune_bandit_pilot


class TemperatureTests(unittest.TestCase):
    def test_mdx_accepts_integer_and_fractional_temperature_without_cooling(self):
        for temperature in ('50', '50.97', '51.16'):
            with self.subTest(temperature=temperature), \
                    patch.object(mdx_engine.subprocess, 'run', return_value=SimpleNamespace(stdout=temperature+'\n')), \
                    patch.object(mdx_engine.time, 'sleep') as sleep:
                mdx_engine.cool_down()
                sleep.assert_not_called()

    def test_mdx_cools_above_threshold_and_continues_after_fractional_drop(self):
        measurements = [SimpleNamespace(stdout='78.25\n'), SimpleNamespace(stdout='77.90\n')]
        messages = []
        with patch.object(mdx_engine.subprocess, 'run', side_effect=measurements), \
                patch.object(mdx_engine.time, 'sleep') as sleep, contextlib.redirect_stdout(io.StringIO()):
            mdx_engine.cool_down(lambda fraction, message: messages.append(message))
        sleep.assert_called_once_with(10)
        self.assertIn('78.25', messages[0])

    def test_bandit_does_not_skip_cooling_when_driver_reports_fraction(self):
        measurements = [SimpleNamespace(stdout='78.25\n'), SimpleNamespace(stdout='77.90\n')]
        with patch.object(finetune_bandit_pilot.subprocess, 'run', side_effect=measurements), \
                patch.object(finetune_bandit_pilot.time, 'sleep') as sleep, contextlib.redirect_stdout(io.StringIO()):
            finetune_bandit_pilot.cool_down()
        sleep.assert_called_once_with(10)


if __name__ == '__main__':
    unittest.main()
