import json

PREFIX = '@@ORIGINAL_TOOL@@'


def emit(stage, fraction=None, message='', **extra):
    print(PREFIX+json.dumps(dict(stage=stage, fraction=fraction, message=message, **extra),
                            ensure_ascii=False), flush=True)


def parse(line):
    if not line.startswith(PREFIX):
        return None
    try:
        return json.loads(line[len(PREFIX):])
    except (ValueError, TypeError):
        return None
