"""Read-only availability check; does not start a camera or call a provider."""

from importlib.util import find_spec
import json


def inspect():
    result = {"cuda_runtime_available": False, "cuda_device_count": 0,
              "realsense_sdk_available": False, "realsense_device_count": None,
              "camera_started": False, "cloud_contacted": False}

    if find_spec("torch") is not None:
        try:
            import torch

            result["cuda_runtime_available"] = torch.cuda.is_available()
            result["cuda_device_count"] = torch.cuda.device_count()
        except (ImportError, OSError, RuntimeError) as error:
            result["cuda_probe_error_class"] = type(error).__name__

    if find_spec("pyrealsense2") is not None:
        try:
            import pyrealsense2

            result["realsense_sdk_available"] = True
            result["realsense_device_count"] = len(pyrealsense2.context().query_devices())
        except (ImportError, OSError, RuntimeError) as error:
            result["realsense_probe_error_class"] = type(error).__name__
    return result


if __name__ == "__main__":
    print(json.dumps(inspect(), indent=2))
