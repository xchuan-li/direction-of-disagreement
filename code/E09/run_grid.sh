#!/bin/zsh
# E09 grid run: record local time before and after
cd "$(dirname "$0")"
date '+%Y-%m-%d %H:%M:%S' > time_start.txt
python3 e09.py grid --procs 8 > grid.log 2>&1
echo "exit=$?" >> grid.log
date '+%Y-%m-%d %H:%M:%S' > time_end.txt
