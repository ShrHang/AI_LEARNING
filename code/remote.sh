#!/usr/bin/env bash
# 从 Arch 调用 Windows OpenSSH。B 机的默认目录为登录用户的主目录。
set -euo pipefail
cd "$(dirname "$0")/.."
host=${PROJECT4_HOST:?请用 PROJECT4_HOST 指定 SSH 别名或 user@host}
run=${2:-}
if [[ ! $run =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$ || $host == -* ]]; then
    echo '用法: code/remote.sh sync|install|check|smoke|train|validate|evaluate|resume|status|fetch 运行编号' >&2
    exit 2
fi
python_bin=.venv/bin/python
remote_python='.\project4\.venv\Scripts\python.exe'
job="project4/jobs/$run"
archive="project4-$run.zip"
worker="$remote_python $job/code/remote.py"
case "$1" in
    sync)
        tmp=$(mktemp -d)
        trap 'rm -f "$tmp/source.zip"; rmdir "$tmp"' EXIT
        "$python_bin" code/remote.py pack "$tmp/source.zip"
        # 只向新目录写入，避免覆盖正在训练的版本。
        ssh "$host" "powershell.exe -NoProfile -NonInteractive -Command New-Item -ItemType Directory -Path $job -ErrorAction Stop"
        scp "$tmp/source.zip" "$host:$job/source.zip"
        ssh "$host" "$remote_python -m zipfile -e $job/source.zip $job"
        ;;
    install)
        ssh "$host" "$remote_python -m pip install -r $job/requirements.txt"
        ;;
    check|smoke|train|validate|evaluate|resume|status)
        action=$1
        shift 2
        # 老快照没有 fit 入口，避免误用老版 train 自动测试。
        if [[ $action == train ]]; then action=fit; fi
        if [[ ${1:-} =~ ^[1-9][0-9]*$ ]]; then
            set -- --batch-size "$@"
        fi
        for arg in "$@"; do
            if [[ ! $arg =~ ^[a-zA-Z0-9_.-]+$ ]]; then
                echo '远程参数只允许字母、数字、下划线、点和短横线' >&2
                exit 2
            fi
        done
        ssh "$host" "$worker $action $*"
        ;;
    fetch)
        out=$("$python_bin" code/remote.py destination "$run")
        ssh "$host" "$worker export"
        scp "$host:$job/results.zip" "$out/$archive"
        "$python_bin" code/remote.py unpack "$out/$archive"
        ;;
    *) echo '未知操作' >&2; exit 2 ;;
esac
