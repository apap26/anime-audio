import argparse
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import soundfile as sf

from finetune_bandit_pilot import mix, family, prepare


class PilotTests(unittest.TestCase):
    def test_mixture_is_exact_sum_with_common_peak_scale(self):
        speech = np.sin(np.arange(48000)/4).astype('float32')
        music = np.cos(np.arange(48000)/9).astype('float32')
        s, m, mixture, gains = mix(speech, music, -3)
        np.testing.assert_array_equal(mixture, s+m)
        np.testing.assert_allclose(s, speech*gains['speech_gain'], atol=1e-7)
        self.assertLessEqual(float(np.abs(mixture).max()),0.900001)
        ratio = 20*np.log10(np.sqrt(np.mean(s*s))/np.sqrt(np.mean(m*m)))
        self.assertAlmostEqual(float(ratio), -3, places=4)

    def test_silence_is_rejected(self):
        with self.assertRaises(ValueError):
            mix(np.zeros(48000),np.ones(48000),3)

    def test_related_releases_share_family(self):
        self.assertEqual(family('Fate Apocrypha - AniLibria.TV'), family('Fate Stay Night - AniLibria.TV'))
        self.assertEqual(family('Honzuki no Gekokujou - AniLibria.TV [720p]'),
                         family('Honzuki no Gekokujou - AniLibria.TV [1080p-LQ]'))

    def test_prepare_uses_only_approved_speech_and_disjoint_sources(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            candidates = root/'speech'
            candidates.mkdir()
            rows = []
            sine = (np.sin(np.arange(48000*2)/20)*0.1).astype('float32')
            for index in range(4):
                path = candidates/f'{index}.flac'
                sf.write(path,sine,48000)
                rows.append(dict(label='clean' if index<3 else 'mild', item_metadata=dict(
                    path=str(path), group=f'Series {index} - AniLibria.TV',start_seconds=0,end_seconds=2)))
            reviews = root/'ratings.json'
            reviews.write_text(json.dumps(rows))
            music = root/'music'
            music.mkdir()
            for name, id_ in [('Training anime OST','train'),('Just Because OST','0kWD_fZpGGI')]:
                sf.write(music/f'{id_}.flac',np.tile(sine,20),48000)
                (music/f'{id_}.info.json').write_text(json.dumps(dict(id=id_,title=name,duration=40)))
            out = root/'out'
            out.mkdir()
            args = argparse.Namespace(out=out, reviews=reviews, candidates=candidates,music=music,
                                      seed=2026,seconds=1,train_examples=2,val_examples=1)
            prepare(args)
            data = json.loads((out/'dataset.json').read_text())
            groups = {split:{x['speech_source']['family'] for x in data['items'] if x['split']==split}
                      for split in ('train','val')}
            self.assertFalse(groups['train'] & groups['val'])
            self.assertTrue(all('3.flac' not in x['speech_source']['path'] for x in data['items']))
            self.assertEqual({x['music_id'] for x in data['items'] if x['split']=='val'}, {'0kWD_fZpGGI'})
            for item in data['items']:
                folder = Path(item['folder'])
                s = sf.read(folder/'speech.wav',dtype='float32')[0]
                m = sf.read(folder/'music.wav',dtype='float32')[0]
                mixture = sf.read(folder/'mixture.wav',dtype='float32')[0]
                np.testing.assert_array_equal(s+m,mixture)


if __name__=='__main__':
    unittest.main()
