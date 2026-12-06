"""
Device configuration utility for Apple Silicon (M3 MPS), CUDA, and CPU fallback.
"""
import os

def get_device():
    """
    Returns the optimal PyTorch device available on the system:
    1. 'mps' for Apple Silicon M1/M2/M3 chips (Metal Performance Shaders)
    2. 'cuda' for NVIDIA GPUs
    3. 'cpu' as fallback
    """
    try:
        import torch
        forced = os.environ.get("LANDSLIDE_DEVICE", "").strip().lower()
        if forced:
            return torch.device(forced)
        if torch.backends.mps.is_available():
            # Enable fallback to CPU for unsupported MPS operators if needed
            os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
            return torch.device("mps")
        elif torch.cuda.is_available():
            return torch.device("cuda")
        else:
            return torch.device("cpu")
    except ImportError:
        return "cpu"

def print_hardware_summary():
    """
    Prints a hardware summary including Apple Silicon M3 acceleration status.
    """
    try:
        import torch
        print("=" * 60)
        print(" HARDWARE & ACCELERATION SUMMARY")
        print("=" * 60)
        print(f" PyTorch Version : {torch.__version__}")
        mps_avail = torch.backends.mps.is_available()
        cuda_avail = torch.cuda.is_available()
        print(f" Apple M-Series MPS Available : {mps_avail}")
        print(f" NVIDIA CUDA Available         : {cuda_avail}")
        active = get_device()
        print(f" Active Target Device          : {active}")
        print("=" * 60)
        return str(active)
    except ImportError:
        print("PyTorch is not installed in the current environment.")
        return "cpu"

if __name__ == "__main__":
    print_hardware_summary()
