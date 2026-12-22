"""Windows 任务的进程入口，明确控制 CUDA 初始化顺序，不修改共享环境。"""
import ctypes
import os
import runpy
import sys
from pathlib import Path


def main():
    backend, target, *options = sys.argv[1:]
    if backend not in ("early", "off") or target not in ("verify", "experiment"):
        raise ValueError("需要指定 early/off 和 verify/experiment")
    if "torch" in sys.modules:
        raise RuntimeError("torch 已提前导入，无法保证 CUDA 初始化顺序")
    if backend == "early":
        # 持有驱动句柄直到目标程序返回。失败时不允许静默切换后端。
        driver = ctypes.WinDLL(str(Path(os.environ["SystemRoot"]) / "System32/nvcuda.dll"))
        driver.cuInit.argtypes = [ctypes.c_uint]
        driver.cuInit.restype = ctypes.c_int
        result = driver.cuInit(0)
        if result != 0:
            raise RuntimeError(f"cuInit(0) 失败，返回值 {result}")
    import torch
    torch.backends.cudnn.enabled = backend == "early"
    if not torch.cuda.is_available() or (backend == "early" and not torch.backends.cudnn.is_available()):
        raise RuntimeError(f"指定的 GPU 后端不可用: {backend}")
    os.environ["PROJECT4_BACKEND"] = backend
    if "--smoke" in options:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    print(f"Python {sys.executable} | torch {torch.__version__} | {torch.cuda.get_device_name()} "
          f"| {backend} | cuDNN {torch.backends.cudnn.version()} enabled={torch.backends.cudnn.enabled}",
          flush=True)
    sys.argv = [str(Path(__file__).with_name(target + ".py")), *options]
    runpy.run_path(sys.argv[0], run_name="__main__")
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
