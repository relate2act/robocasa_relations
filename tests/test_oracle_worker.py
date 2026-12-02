"""Tests for isolated CPU and GPU oracle-worker environments."""

from robocasa_relations.scripts.oracle_worker import _attempt_environment


def test_cpu_attempt_environment_disables_gpu_visibility(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7")
    monkeypatch.setenv("MUJOCO_EGL_DEVICE_ID", "7")

    environment = _attempt_environment("cpu0")

    assert "CUDA_VISIBLE_DEVICES" not in environment
    assert "MUJOCO_EGL_DEVICE_ID" not in environment
    assert environment["MUJOCO_GL"] == "egl"
    assert environment["OMP_NUM_THREADS"] == "1"


def test_gpu_attempt_environment_selects_requested_device(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    environment = _attempt_environment("3")

    assert environment["CUDA_VISIBLE_DEVICES"] == "3"
    assert environment["MUJOCO_EGL_DEVICE_ID"] == "3"
    assert environment["MUJOCO_GL"] == "egl"
