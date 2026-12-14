"""Native Qt desktop window. No neural dependencies in the UI process."""
import json
from pathlib import Path
import sys

from PySide6.QtCore import QProcess, QProcessEnvironment, QSettings, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QIcon
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow,
    QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget, QAbstractItemView,
)

from .events import parse
from .pipeline import Job, ROOT, preflight, unique_output


class Window(QMainWindow):
    def __init__(self, settings=None):
        super().__init__()
        self.setWindowTitle('Разбор оригинала')
        self.setWindowIcon(QIcon(str(Path(__file__).with_name('icon.svg'))))
        self.resize(1000, 820)
        self.setAcceptDrops(True)
        self.settings = settings or QSettings('AnimeAudio', 'OriginalTool')
        self.jobs = []
        self.media = None
        self.probe_source = None
        self.pending_probe = None
        self.active_index = None
        self.stop_queue = False
        self.buffer = b''

        panel = QWidget()
        self.setCentralWidget(panel)
        layout = QVBoxLayout(panel)
        title = QLabel('Разбор оригинала')
        title.setStyleSheet('font-size: 25px; font-weight: 600; margin: 5px 0;')
        layout.addWidget(title)
        layout.addWidget(QLabel('MDX — основа фона и голос · BandIt — речь, музыка и эффекты для восстановления'))

        source_group = QGroupBox('Исходник и результат')
        form = QFormLayout(source_group)
        self.source = QLineEdit()
        self.source.setPlaceholderText('Видео или аудио — можно перетащить файл в окно')
        choose = QPushButton('Выбрать файл…')
        choose.clicked.connect(self.choose_source)
        self.source.editingFinished.connect(self.probe)
        form.addRow('Исходник', self.with_button(self.source, choose))
        self.track = QComboBox()
        self.track.addItem('Сначала выберите файл')
        self.track.setEnabled(False)
        form.addRow('Аудиодорожка', self.track)
        self.source_info = QLabel('Выход: stereo WAV · 48 кГц · float32 · без нормализации')
        self.source_info.setWordWrap(True)
        form.addRow('', self.source_info)
        self.output = QLineEdit(str(self.settings.value('output_parent', str(ROOT/'outputs/originals'))))
        choose_out = QPushButton('Выбрать папку…')
        choose_out.clicked.connect(self.choose_output)
        form.addRow('Каталог проектов', self.with_button(self.output, choose_out))
        layout.addWidget(source_group)

        options = QGroupBox('Что извлечь')
        options_layout = QVBoxLayout(options)
        self.mdx = QCheckBox('MDX-Net Inst HQ 3 — голос и фон (instrumental) · CUDA')
        self.mdx.setChecked(self.settings.value('mdx', True, type=bool))
        self.bandit = QCheckBox('BandIt stereo — речь, музыка и SFX отдельными дорожками · CUDA')
        self.bandit.setChecked(self.settings.value('bandit', True, type=bool))
        options_layout.addWidget(self.mdx)
        options_layout.addWidget(self.bandit)
        note = QLabel('Выходы BandIt дают дополнительные варианты для ручного восстановления. Фон MDX уже может содержать SFX.')
        note.setWordWrap(True)
        options_layout.addWidget(note)
        clip_row = QHBoxLayout()
        self.clip = QCheckBox('Только фрагмент')
        self.start = QDoubleSpinBox()
        self.duration = QDoubleSpinBox()
        for spin in (self.start, self.duration):
            spin.setDecimals(3)
            spin.setMaximum(10_000_000)
            spin.setSuffix(' с')
            spin.setEnabled(False)
        self.duration.setMinimum(.001)
        self.duration.setValue(30.)
        self.clip.toggled.connect(self.start.setEnabled)
        self.clip.toggled.connect(self.duration.setEnabled)
        clip_row.addWidget(self.clip)
        clip_row.addWidget(QLabel('Начало'))
        clip_row.addWidget(self.start)
        clip_row.addWidget(QLabel('Длина'))
        clip_row.addWidget(self.duration)
        clip_row.addStretch()
        options_layout.addLayout(clip_row)
        layout.addWidget(options)

        buttons = QHBoxLayout()
        add = QPushButton('Добавить в очередь')
        add.clicked.connect(self.add_job)
        self.remove = QPushButton('Убрать из очереди')
        self.remove.clicked.connect(self.remove_jobs)
        self.run_button = QPushButton('Запустить')
        self.run_button.setDefault(True)
        self.run_button.clicked.connect(self.start_queue)
        self.stop_button = QPushButton('Остановить')
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop)
        for button in (add, self.remove):
            buttons.addWidget(button)
        buttons.addStretch()
        buttons.addWidget(self.run_button)
        buttons.addWidget(self.stop_button)
        layout.addLayout(buttons)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(['Исходник', 'Дорожка', 'Обработка', 'Состояние'])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in (1, 2, 3):
            self.table.horizontalHeader().setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemDoubleClicked.connect(lambda item: self.open_output())
        self.table.setMinimumHeight(115)
        layout.addWidget(self.table, 1)
        self.stage = QLabel('Готов к работе. Каждое задание создаёт отдельную папку с WAV.')
        self.stage.setWordWrap(True)
        layout.addWidget(self.stage)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        self.progress.setFormat('%p%')
        layout.addWidget(self.progress)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(2500)
        self.log.setPlaceholderText('Здесь появится журнал обработки')
        layout.addWidget(self.log, 1)
        bottom = QHBoxLayout()
        bottom.addWidget(QLabel('6 WAV: оригинал · MDX голос/фон · BandIt речь/музыка/SFX'))
        bottom.addStretch()
        open_button = QPushButton('Открыть результат')
        open_button.clicked.connect(self.open_output)
        bottom.addWidget(open_button)
        layout.addLayout(bottom)

        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.read_output)
        self.process.finished.connect(self.finished)
        self.process.errorOccurred.connect(self.process_error)
        self.prober = QProcess(self)
        self.prober.finished.connect(self.probed)
        if self.settings.value('geometry'):
            self.restoreGeometry(self.settings.value('geometry'))

    @staticmethod
    def with_button(edit, button):
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(edit, 1)
        layout.addWidget(button)
        return row

    def choose_source(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Оригинал видео или аудио',
            str(self.settings.value('input_dir', str(Path.home()/'Загрузки'))),
            'Видео и аудио (*.mp4 *.mkv *.mov *.webm *.avi *.wav *.flac *.mp3 *.m4a *.ogg *.opus *.aac);;Все файлы (*)')
        if path:
            self.source.setText(path)
            self.settings.setValue('input_dir', str(Path(path).parent))
            self.probe()

    def choose_output(self):
        path = QFileDialog.getExistingDirectory(self, 'Каталог для новых проектов', self.output.text())
        if path:
            self.output.setText(path)

    def probe(self):
        path = self.source.text().strip()
        if not path:
            return
        if self.prober.state() != QProcess.ProcessState.NotRunning:
            self.pending_probe = path
            return
        self.probe_source = path
        self.media = None
        self.track.clear()
        self.track.addItem('Чтение аудиодорожек…')
        self.track.setEnabled(False)
        self.prober.setWorkingDirectory(str(ROOT))
        self.prober.start(sys.executable, ['-m', 'original_tool', 'probe', path])

    def probed(self, code, status):
        current = self.source.text().strip()
        if self.probe_source == current:
            try:
                if code:
                    raise ValueError(bytes(self.prober.readAllStandardError()).decode('utf-8', 'replace').strip())
                self.media = json.loads(bytes(self.prober.readAllStandardOutput()))
                self.track.clear()
                for track in self.media['tracks']:
                    label = f"{track['ordinal']+1}. {track['language']} · {track['codec']} · {track['channels']} ch"
                    if track['title']:
                        label += ' · '+track['title']
                    self.track.addItem(label, track['ordinal'])
                self.track.setEnabled(True)
                duration = self.media['duration']
                self.source_info.setText(f'{duration/60:.2f} мин · Выход: stereo 48 кГц float32. '
                                        'Многоканальный исходник будет сведён в stereo.')
            except (ValueError, KeyError) as error:
                self.media = None
                self.track.clear()
                self.track.addItem('Не удалось прочитать файл')
                self.source_info.setText(str(error))
        if self.pending_probe:
            self.pending_probe = None
            self.probe()

    def add_job(self):
        try:
            path = Path(self.source.text().strip()).expanduser().resolve()
            if self.media is None or self.media['source'] != str(path):
                self.probe()
                raise ValueError('Сначала выберите файл и дождитесь списка аудиодорожек')
            if not self.output.text().strip():
                raise ValueError('Выберите каталог проектов')
            output = unique_output(Path(self.output.text()).expanduser(), path.stem,
                                   [entry['job'].output for entry in self.jobs])
            job = Job(path, output, audio_track=self.track.currentData(), mdx=self.mdx.isChecked(),
                      bandit=self.bandit.isChecked(), start=self.start.value() if self.clip.isChecked() else 0.,
                      duration=self.duration.value() if self.clip.isChecked() else None)
            job.validate()
            preflight(job)
        except (ValueError, OSError) as error:
            QMessageBox.information(self, 'Задание', str(error))
            return False
        self.jobs.append(dict(job=job, status='В очереди'))
        self.refresh_table()
        self.table.selectRow(len(self.jobs)-1)
        return True

    def refresh_table(self):
        self.table.setRowCount(len(self.jobs))
        for row, entry in enumerate(self.jobs):
            job = entry['job']
            name = job.source.name
            if job.duration is not None:
                name += f' [{job.start:g} + {job.duration:g} с]'
            mode = ' + '.join(n for n, enabled in [('MDX', job.mdx), ('BandIt', job.bandit)] if enabled)
            for column, text in enumerate((name, str(job.audio_track+1), mode, entry['status'])):
                item = QTableWidgetItem(text)
                item.setToolTip(str(job.output))
                self.table.setItem(row, column, item)

    def remove_jobs(self):
        if self.active_index is not None:
            return
        rows = sorted({item.row() for item in self.table.selectedItems()}, reverse=True)
        for row in rows:
            del self.jobs[row]
        self.refresh_table()

    def start_queue(self):
        if not any(entry['status'] == 'В очереди' for entry in self.jobs) and not self.add_job():
            return
        self.stop_queue = False
        self.start_next()

    def start_next(self):
        indices = [i for i, entry in enumerate(self.jobs) if entry['status'] == 'В очереди']
        if self.stop_queue or not indices:
            self.run_button.setEnabled(True)
            self.stop_button.setEnabled(False)
            self.remove.setEnabled(True)
            return
        index = indices[0]
        self.active_index = index
        entry = self.jobs[index]
        job = entry['job']
        entry['status'] = 'Обработка'
        self.refresh_table()
        self.table.selectRow(index)
        self.progress.setValue(0)
        self.stage.setText('Подготовка: '+job.source.name)
        self.log.appendPlainText('\n=== '+job.source.name+' → '+str(job.output)+' ===')
        self.run_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.remove.setEnabled(False)
        self.buffer = b''
        args = ['-u', '-m', 'original_tool', 'run', str(job.source), '--out', str(job.output),
                '--audio-track', str(job.audio_track), '--start', str(job.start)]
        if not job.mdx:
            args.append('--no-mdx')
        if not job.bandit:
            args.append('--no-bandit')
        if job.duration is not None:
            args += ['--duration', str(job.duration)]
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert('PYTHONPATH', str(ROOT))
        self.process.setProcessEnvironment(environment)
        self.process.setWorkingDirectory(str(ROOT))
        self.process.start(sys.executable, args)

    def consume(self, raw):
        line = raw.decode('utf-8', 'replace').strip()
        if not line:
            return
        event = parse(line)
        if event:
            if event.get('fraction') is not None:
                self.progress.setValue(round(1000*event['fraction']))
            if event.get('message'):
                self.stage.setText(event['message'])
                self.log.appendPlainText(event['message'])
        else:
            self.log.appendPlainText(line)

    def read_output(self):
        self.buffer += bytes(self.process.readAllStandardOutput()).replace(b'\r', b'\n')
        lines = self.buffer.split(b'\n')
        self.buffer = lines.pop()
        for line in lines:
            self.consume(line)

    def finished(self, code, status):
        self.read_output()
        if self.buffer:
            self.consume(self.buffer)
            self.buffer = b''
        if self.active_index is None:
            return
        self.jobs[self.active_index]['status'] = 'Готово' if code == 0 else 'Остановлено' if self.stop_queue or code == 130 else 'Ошибка'
        self.active_index = None
        self.refresh_table()
        if code == 0:
            self.progress.setValue(1000)
        QTimer.singleShot(0, self.start_next)

    def process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.log.appendPlainText('Не удалось запустить обработчик: '+self.process.errorString())
            self.finished(1, QProcess.ExitStatus.CrashExit)

    def stop(self):
        self.stop_queue = True
        self.stage.setText('Остановка текущего задания…')
        self.stop_button.setEnabled(False)
        self.process.terminate()
        QTimer.singleShot(8000, lambda: self.process.kill()
                          if self.stop_queue and self.process.state() != QProcess.ProcessState.NotRunning else None)

    def open_output(self):
        row = self.table.currentRow()
        path = self.jobs[row]['job'].output if 0 <= row < len(self.jobs) else Path(self.output.text())
        if path.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and any(url.isLocalFile() for url in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event):
        for url in event.mimeData().urls():
            if url.isLocalFile() and Path(url.toLocalFile()).is_file():
                self.source.setText(url.toLocalFile())
                self.probe()
                event.acceptProposedAction()
                break

    def closeEvent(self, event):
        self.stop_queue = True
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self.process.terminate()
            if not self.process.waitForFinished(7000):
                self.process.kill()
                self.process.waitForFinished(1000)
        if self.prober.state() != QProcess.ProcessState.NotRunning:
            self.prober.kill()
            self.prober.waitForFinished(1000)
        self.settings.setValue('geometry', self.saveGeometry())
        self.settings.setValue('output_parent', self.output.text())
        self.settings.setValue('mdx', self.mdx.isChecked())
        self.settings.setValue('bandit', self.bandit.isChecked())
        event.accept()


def launch():
    app = QApplication(sys.argv[:1])
    app.setApplicationName('Разбор оригинала')
    window = Window()
    window.show()
    return app.exec()
