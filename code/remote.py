"""双机传输和 Windows 任务入口。远程启动前仅需 Python 标准库。"""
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
        if "comparison.csv" not in archive.namelist():
            raise ValueError("未找到完整评估结果")
        archive.extractall(path.parent)
    print(f"已取回 {path.parent}")


def check():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("请检查 B 机的 NVIDIA 驱动及 PyTorch CUDA 版本")
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    subprocess.run([sys.executable, str(JOB / "code/verify.py"), "--cuda"], check=True,
                   env=dict(os.environ, PYTHONIOENCODING="utf-8"))


def schedule(action):
    check()
    settings = JOB / "options.json"
    if action == "resume":
        if not settings.exists():
            raise FileNotFoundError("请先启动 smoke 或 train")
    else:
        if settings.exists() or RESULT.exists():
            raise FileExistsError("该编号已使用，请使用 resume 或新编号")
        options = ["--smoke"] if action == "smoke" else []
        if len(sys.argv) == 3:
            options += ["--batch-size", str(int(sys.argv[2]))]
        settings.write_text(json.dumps(options), encoding="utf-8")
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
    Start-ScheduledTask -TaskName $name
    """
    env = dict(os.environ, P4_JOB=str(JOB), P4_ID=JOB.name, P4_PYTHON=sys.executable)
    subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                   env=env, check=True)
    print("已请求启动，请用 status 核对日志和进度")


def worker():
    options = json.loads((JOB / "options.json").read_text(encoding="utf-8"))
    command = [sys.executable, "-u", "code/experiment.py", "--root", str(ROOT),
               "--device", "cuda", "--run", JOB.name, "--resume", *options]
    STATUS.write_text("running", encoding="utf-8")
    with LOG.open("a", encoding="utf-8") as log:
        result = subprocess.run(command, cwd=JOB, stdout=log, stderr=subprocess.STDOUT,
                                env=dict(os.environ, PYTHONIOENCODING="utf-8"))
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
        check()
    elif action in ("smoke", "train", "resume"):
        schedule(action)
    elif action == "worker":
        worker()
    elif action == "status":
        print(STATUS.read_text(encoding="utf-8") if STATUS.exists() else "not started")
        if LOG.exists():
            print("\n".join(LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-12:]))
    elif action == "export":
        if not STATUS.exists() or STATUS.read_text(encoding="utf-8") != "done":
            raise RuntimeError("训练与评估尚未成功结束")
        export(RESULT, JOB / "results.zip")
    else:
        raise ValueError(action)


if __name__ == "__main__":
    if os.name == "nt":
        sys.stdout.reconfigure(encoding="utf-8")
    main()
