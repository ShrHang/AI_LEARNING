"""双机传输和 Windows 任务入口。远程启动前仅需 Python 标准库。"""
import argparse
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

JOB = Path(__file__).resolve().parents[1]
ROOT = JOB.parent.parent / "work"
RESULT = ROOT / "results" / JOB.name
LOG = JOB / "training.log"
STATUS = JOB / "status.txt"
EXTENSIONS = {".json", ".csv", ".png"}


def pack(path):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for file in [JOB / "requirements.txt", *sorted((JOB / "code").glob("*.py"))]:
            archive.write(file, file.relative_to(JOB))


def export(folder, path):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for file in folder.rglob("*"):
            if file.is_file() and file.suffix in EXTENSIONS:
                archive.write(file, file.relative_to(folder))


def unpack(path):
    with zipfile.ZipFile(path) as archive:
        for item in archive.infolist():
            file = Path(item.filename)
            if file.is_absolute() or ".." in file.parts or file.suffix not in EXTENSIONS:
                raise ValueError(f"结果包包含意外文件 {file}")
        if not {"comparison.csv", "training.csv"}.intersection(archive.namelist()):
            raise ValueError("未找到训练或评估结果")
        archive.extractall(path.parent)
    print(f"已取回 {path.parent}")


def check(backend):
    subprocess.run([sys.executable, "-u", str(JOB / "code/cuda_entry.py"),
                    backend, "verify", "--cuda"], check=True,
                   env=dict(os.environ, PYTHONIOENCODING="utf-8"))


def parse_options(action, argv):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    if action in ("smoke", "fit", "check"):
        parser.add_argument("--backend", choices=("off", "early"), default="off")
    if action in ("fit", "smoke"):
        parser.add_argument("--batch-size", type=int)
        parser.add_argument("--epochs", type=int)
        parser.add_argument("--patience", type=int)
        parser.add_argument("--lr", type=float)
        parser.add_argument("--dropout", type=float)
    if action in ("fit", "smoke", "validate", "evaluate"):
        parser.add_argument("--models", nargs="+", choices=("gru", "attention", "transformer"))
    if action == "evaluate":
        parser.add_argument("--beam", type=int, default=4)
    args = vars(parser.parse_args(argv))
    for key in ("batch_size", "epochs", "patience"):
        if args.get(key) is not None and args[key] < 1:
            parser.error(f"{key} 应为正整数")
    if args.get("lr") is not None and not 0 < args["lr"] < 1:
        parser.error("学习率超出范围")
    if args.get("dropout") is not None and not 0 <= args["dropout"] < 1:
        parser.error("dropout 超出范围")
    if not 2 <= args.get("beam", 4) <= 32:
        parser.error("束宽应在 2 到 32 之间")
    if args.get("models") and len(set(args["models"])) != len(args["models"]):
        parser.error("请勿重复指定模型")
    return {k: v for k, v in args.items() if v is not None}


def schedule(action):
    params = parse_options(action, sys.argv[2:])
    settings = JOB / "options.json"
    if action in ("resume", "validate", "evaluate"):
        options = json.loads(settings.read_text(encoding="utf-8"))
        if action != "resume":
            if options["stage"] not in ("train", "validate") or not STATUS.exists() or STATUS.read_text() != "done":
                raise ValueError("请先完成正式训练，再进行验证或评估")
            if "models" in options and not set(params.get("models", [])).issubset(options["models"]):
                raise ValueError("只能选择上一阶段已完成的模型")
            options.update(stage=action, **params)
    else:
        if settings.exists() or RESULT.exists():
            raise FileExistsError("该编号已使用，请使用 resume 或新编号")
        options = dict(stage="all" if action == "smoke" else "train", **params)
    check(options["backend"])
    if STATUS.exists() and STATUS.read_text() in ("running", "queued"):
        # 异常关机后可能残留旧状态，以下由任务计划程序判断是否仍在运行。
        print("正在核对计划任务状态")
    # 以已登录用户运行，任务调度器持有进程。路径通过环境传递，保留空格。
    script = r"""
    $ErrorActionPreference = 'Stop'
    $name = 'Project4-' + $env:P4_ID
    $old = Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue
    if ($old -and $old.State -in 'Running','Queued') { throw 'Already running' }
    $user = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
    $principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive
    $action = New-ScheduledTaskAction -Execute $env:P4_PYTHON -WorkingDirectory $env:P4_JOB -Argument 'code\remote.py worker'
    $settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew
    Register-ScheduledTask -TaskName $name -Action $action -Principal $principal -Settings $settings -Force | Out-Null
    Set-Content -LiteralPath (Join-Path $env:P4_JOB 'options.json') -Value $env:P4_OPTIONS -Encoding Ascii -NoNewline
    Set-Content -LiteralPath (Join-Path $env:P4_JOB 'status.txt') -Value 'queued' -Encoding Ascii -NoNewline
    Start-ScheduledTask -TaskName $name
    """
    env = dict(os.environ, P4_JOB=str(JOB), P4_ID=JOB.name, P4_PYTHON=sys.executable,
               P4_OPTIONS=json.dumps(options))
    subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                   env=env, check=True)
    print("已请求启动，请用 status 核对日志和进度")


def worker():
    options = json.loads((JOB / "options.json").read_text(encoding="utf-8"))
    backend = options.pop("backend")
    stage = options["stage"]
    command = [sys.executable, "-u", "code/cuda_entry.py", backend, "experiment",
               "--root", str(ROOT), "--device", "cuda", "--run", JOB.name]
    if stage == "all":
        command.append("--smoke")
    if stage in ("train", "all"):
        command.append("--resume")
    for key, value in options.items():
        command.append("--" + key.replace("_", "-"))
        command.extend(value if isinstance(value, list) else [str(value)])
    STATUS.write_text("running", encoding="utf-8")
    with LOG.open("a", encoding="utf-8") as log:
        result = subprocess.run(command, cwd=JOB, stdout=log, stderr=subprocess.STDOUT,
                                env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    (JOB / "exitcode.txt").write_text(str(result.returncode), encoding="utf-8")
    STATUS.write_text("done" if result.returncode == 0 else "failed", encoding="utf-8")
    sys.exit(result.returncode)


def main():
    action = sys.argv[1]
    if action == "pack":
        pack(Path(sys.argv[2]))
    elif action == "destination":
        from data import setup
        root = setup()
        folder = root / "results/remote" / sys.argv[2]
        folder.mkdir(parents=True, exist_ok=True)
        print(folder)
    elif action == "unpack":
        unpack(Path(sys.argv[2]))
    elif action == "check":
        check(parse_options(action, sys.argv[2:])["backend"])
    elif action in ("smoke", "fit", "resume", "validate", "evaluate"):
        schedule(action)
    elif action == "worker":
        worker()
    elif action == "status":
        status = STATUS.read_text(encoding="utf-8") if STATUS.exists() else "not started"
        print(status)
        if status in ("done", "failed") and (JOB / "exitcode.txt").exists():
            print("exit", (JOB / "exitcode.txt").read_text())
        if LOG.exists():
            print("\n".join(LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-12:]))
    elif action == "export":
        if not STATUS.exists() or STATUS.read_text(encoding="utf-8") != "done":
            raise RuntimeError("当前阶段尚未成功结束")
        export(RESULT, JOB / "results.zip")
    else:
        raise ValueError(action)


if __name__ == "__main__":
    if os.name == "nt":
        sys.stdout.reconfigure(encoding="utf-8")
    main()
