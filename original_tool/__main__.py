import argparse
import json
from pathlib import Path
import signal
import sys
import traceback

from .events import emit
from .pipeline import Cancelled, Job, Runner, probe_media


def main():
    parser = argparse.ArgumentParser(description='Разбор оригинала: MDX фон/голос и BandIt речь/музыка/SFX')
    sub = parser.add_subparsers(dest='command')
    sub.add_parser('gui', help='Открыть окно инструмента')
    probe = sub.add_parser('probe', help='Показать аудиодорожки файла')
    probe.add_argument('source', type=Path)
    run = sub.add_parser('run', help='Обработать файл из командной строки')
    run.add_argument('source', type=Path)
    run.add_argument('--out', type=Path, required=True)
    run.add_argument('--audio-track', type=int, default=0, help='Номер аудиодорожки с нуля')
    run.add_argument('--no-mdx', action='store_true')
    run.add_argument('--no-bandit', action='store_true')
    run.add_argument('--start', type=float, default=0.)
    run.add_argument('--duration', type=float)
    args = parser.parse_args()
    if args.command in (None, 'gui'):
        from .gui import launch
        return launch()
    if args.command == 'probe':
        try:
            print(json.dumps(probe_media(args.source), ensure_ascii=False))
            return 0
        except Exception as error:
            print(str(error), file=sys.stderr)
            return 1
    runner = Runner(Job(source=args.source, output=args.out, audio_track=args.audio_track,
                        mdx=not args.no_mdx, bandit=not args.no_bandit, start=args.start, duration=args.duration))

    def cancel(signum, frame):
        raise Cancelled('Обработка остановлена пользователем')

    signal.signal(signal.SIGTERM, cancel)
    signal.signal(signal.SIGINT, cancel)
    try:
        runner.run()
        return 0
    except (Cancelled, KeyboardInterrupt):
        runner.stop_child()
        emit('cancelled', message='Обработка остановлена; готовые файлы и лог сохранены')
        return 130
    except Exception as error:
        runner.stop_child()
        traceback.print_exc()
        emit('error', message=str(error))
        return 1


if __name__ == '__main__':
    sys.exit(main())
