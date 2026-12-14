"""Real FFmpeg track selection, non-clobber, cancellation and Qt integration."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from .pipeline import Job, Runner, probe_media, unique_output


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix='original-tool-tests-', dir='/tmp/opencode')
        cls.root = Path(cls.temporary.name)
        cls.media = cls.root/'две дорожки.mkv'
        subprocess.run(['ffmpeg','-nostdin','-v','error','-f','lavfi','-i','sine=frequency=440:duration=0.25',
                        '-f','lavfi','-i','sine=frequency=880:duration=0.25','-map','0:a','-map','1:a',
                        '-ac','2','-ar','48000','-c:a','pcm_s16le','-metadata:s:a:0','language=jpn',
                        '-metadata:s:a:1','language=rus',str(cls.media)],check=True)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_second_track_is_decoded_without_summing_or_selecting_first(self):
        media = probe_media(self.media)
        self.assertEqual([t['language'] for t in media['tracks']], ['jpn','rus'])
        out = self.root/'selected-track'
        out.mkdir()
        job = Job(self.media,out,audio_track=1)
        with contextlib.redirect_stdout(io.StringIO()):
            result = Runner(job).decode(media)
        def raw(path,track):
            return subprocess.run(['ffmpeg','-nostdin','-v','error','-i',str(path),'-map',f'0:a:{track}',
                                   '-ac','2','-ar','48000','-f','f32le','pipe:1'],capture_output=True,check=True).stdout
        self.assertEqual(raw(result,0),raw(self.media,1))
        self.assertNotEqual(raw(result,0),raw(self.media,0))

    def test_existing_output_is_never_overwritten(self):
        out = self.root/'user-output'
        out.mkdir()
        marker = out/'ручной монтаж.txt'
        marker.write_text('Keep my work',encoding='utf-8')
        with self.assertRaises(ValueError):
            Job(self.media,out).validate()
        self.assertEqual(marker.read_text(),'Keep my work')

    def test_pending_and_existing_jobs_have_distinct_output_directories(self):
        first = unique_output(self.root,'episode')
        second = unique_output(self.root,'episode',[first])
        first.mkdir()
        self.assertEqual(unique_output(self.root,'episode',[second]).name,'episode_original_03')

    def test_bad_clip_configuration_fails_before_job_files_are_created(self):
        for start,duration in ((-1,None),(float('nan'),None),(0,0),(0,float('inf'))):
            with self.subTest(start=start,duration=duration), self.assertRaises(ValueError):
                Job(self.media,self.root/'invalid',start=start,duration=duration).validate()
        self.assertFalse((self.root/'invalid').exists())

    def test_stop_terminates_worker_and_its_child_process(self):
        marker = self.root/'child-pid'
        runner = Runner(Job(self.media,self.root/'cancelled'))
        code = ('import subprocess,sys,time; from pathlib import Path; '
                'p=subprocess.Popen([sys.executable,"-c","import time; time.sleep(120)"]); '
                'Path(sys.argv[1]).write_text(str(p.pid)); print("ready",flush=True); time.sleep(120)')
        errors = []
        def invoke():
            try:
                runner.command([sys.executable,'-u','-c',code,str(marker)],'test',0.,1.)
            except RuntimeError as error:
                errors.append(error)
        with contextlib.redirect_stdout(io.StringIO()):
            thread = threading.Thread(target=invoke)
            thread.start()
            deadline = time.monotonic()+10
            while not marker.exists() and time.monotonic()<deadline:
                time.sleep(.02)
            self.assertTrue(marker.exists())
            child_pid = int(marker.read_text())
            leader = runner.active
            runner.stop_child()
            thread.join(10)
        self.assertFalse(thread.is_alive())
        self.assertIsNotNone(leader.poll())
        status = Path(f'/proc/{child_pid}/stat')
        # A just-killed orphan may briefly be a zombie awaiting init's reap.
        if status.exists():
            self.assertEqual(status.read_text().split(') ',1)[1].split()[0],'Z')
        self.assertEqual(len(errors),1)


@unittest.skipUnless(__import__('importlib.util',fromlist=['find_spec']).find_spec('PySide6'), 'System PySide6 required')
class GuiTests(unittest.TestCase):
    def test_probe_and_queue_capture_track_clip_and_model_choices(self):
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication
        from .gui import Window
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory(prefix='original-tool-gui-',dir='/tmp/opencode') as temporary:
            root = Path(temporary)
            media = root/'input.wav'
            subprocess.run(['ffmpeg','-nostdin','-v','error','-f','lavfi','-i','sine=duration=1',str(media)],check=True)
            window = Window(QSettings(str(root/'settings.ini'),QSettings.Format.IniFormat))
            window.source.setText(str(media))
            window.output.setText(str(root/'projects'))
            window.probe()
            deadline = time.monotonic()+10
            while window.media is None and time.monotonic()<deadline:
                app.processEvents()
                time.sleep(.01)
            self.assertIsNotNone(window.media)
            window.bandit.setChecked(False)
            window.clip.setChecked(True)
            window.start.setValue(.125)
            window.duration.setValue(.5)
            self.assertTrue(window.add_job())
            job = window.jobs[0]['job']
            self.assertEqual(job.audio_track,0)
            self.assertEqual(job.start,.125)
            self.assertEqual(job.duration,.5)
            self.assertTrue(job.mdx)
            self.assertFalse(job.bandit)
            self.assertEqual(window.table.rowCount(),1)
            window.show()
            app.processEvents()
            window.grab().save('/tmp/opencode/original_tool_window.png')
            window.close()
            app.processEvents()


if __name__=='__main__':
    unittest.main()
