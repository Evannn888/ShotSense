"""Check local CUDA access and a small float32 calculation; emit JSON only."""
import json
import sys


def check_cuda():
    report = {
        "status": "fail",
        "python_executable": sys.executable,
        "python_version": sys.version,
    }
    stage = "import_torch"
    try:
        import torch

        report["torch_version"] = torch.__version__
        report["cuda_runtime_version"] = torch.version.cuda
        try:
            import torchvision

            report["torchvision_version"] = torchvision.__version__
        except Exception as error:
            report["torchvision_error"] = f"{type(error).__name__}: {error}"

        stage = "cuda_access"
        report["cuda_available"] = torch.cuda.is_available()
        report["compiled_cuda_architectures"] = torch.cuda.get_arch_list()
        if not report["cuda_available"]:
            if torch.version.cuda is None:
                raise RuntimeError("This PyTorch build has no CUDA runtime.")
            raise RuntimeError(
                "CUDA is unavailable in this process. Check NVIDIA driver and "
                "device access; a sandbox may hide /dev/nvidia* devices."
            )

        stage = "device_info"
        device = torch.device("cuda:0")
        properties = torch.cuda.get_device_properties(device)
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        report["gpu"] = {
            "index": 0,
            "name": properties.name,
            "compute_capability": [properties.major, properties.minor],
            "total_memory_bytes": total_bytes,
            "free_memory_bytes": free_bytes,
        }

        stage = "float32_matmul"
        # Full float32 precision keeps this a comparison with the CPU reference.
        torch.set_float32_matmul_precision("highest")
        generator = torch.Generator(device="cpu").manual_seed(0)
        left = torch.randn((64, 64), generator=generator, dtype=torch.float32)
        right = torch.randn((64, 64), generator=generator, dtype=torch.float32)
        with torch.inference_mode():
            expected = left @ right
            actual_gpu = left.to(device) @ right.to(device)
            torch.cuda.synchronize(device)
            actual = actual_gpu.cpu()
        if not torch.isfinite(actual).all().item():
            raise RuntimeError("CUDA matrix multiplication returned non-finite values.")
        difference = (actual - expected).abs()
        atol = rtol = 1e-4
        matches = torch.allclose(actual, expected, atol=atol, rtol=rtol)
        report["float32_matmul"] = {
            "shape": [64, 64],
            "max_absolute_error": difference.max().item(),
            "mean_absolute_error": difference.mean().item(),
            "absolute_tolerance": atol,
            "relative_tolerance": rtol,
            "matches_cpu": matches,
            "synchronized": True,
        }
        report["gpu"]["allocated_memory_bytes"] = torch.cuda.memory_allocated(device)
        report["gpu"]["reserved_memory_bytes"] = torch.cuda.memory_reserved(device)
        if not matches:
            raise RuntimeError("CUDA float32 result differs from CPU beyond tolerance.")
        report["status"] = "pass"
    except Exception as error:
        report["failed_stage"] = stage
        report["error"] = f"{type(error).__name__}: {error}"
    return report


if __name__ == "__main__":
    result = check_cuda()
    print(json.dumps(result, indent=2, allow_nan=False))
    sys.exit(0 if result["status"] == "pass" else 1)
