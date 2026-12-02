import importlib

import torch
import warp as wp
import onnxruntime as ort


def test_package_imports():
    packages = [
        "john_robotics",
        "mjlab",
        "mujoco",
        "mujoco_warp",
        "onnx",
    ]

    for package in packages:
        importlib.import_module(package)


def test_pytorch_cuda():
    assert torch.cuda.is_available()

    x = torch.ones(10, device="cuda")
    assert x.sum().item() == 10


def test_warp_cuda():
    wp.init()
    assert wp.is_cuda_available()


def test_onnx_runtime():
    assert "CPUExecutionProvider" in ort.get_available_providers()
