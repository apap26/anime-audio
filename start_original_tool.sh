#!/bin/sh
ROOT=$(dirname "$(readlink -f "$0")")
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec python3 -m original_tool "$@"
