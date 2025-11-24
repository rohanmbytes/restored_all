import torch, time

print("==== PyTorch + CUDA Diagnostic ====")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Compiled CUDA version: {torch.version.cuda}")

# Torchvision test
try:
    import torchvision
    from torchvision.ops import nms
    vision_ok = True
except Exception as e:
    vision_ok = False
    vision_err = e

print(f"torchvision version: {torchvision.__version__ if 'torchvision' in globals() else 'Not Installed'}")
print(f"torchvision.ops.nms available: {vision_ok}")

if not vision_ok:
    print("\nERROR: torchvision not compatible with current PyTorch build.")
    print(f"Exception: {vision_err}")
    raise SystemExit("Fix torchvision before continuing.")

# GPU availability
if not torch.cuda.is_available():
    raise SystemExit("CUDA is NOT available in this environment.")

device_index = torch.cuda.current_device()
print(f"Current CUDA device index: {device_index}")
print(f"Device name: {torch.cuda.get_device_name(device_index)}")

# Allocate tensors
print("\nAllocating test tensor on GPU...")
x = torch.randn(2000, 2000, device='cuda')
y = torch.randn(2000, 2000, device='cuda')

# Warm-up
_ = torch.mm(x, y)
torch.cuda.synchronize()

# Matmul benchmark
print("Running matrix multiplication test...")
start = time.time()
for _ in range(5):
    z = torch.mm(x, y)
torch.cuda.synchronize()
end = time.time()

print(f"Mean value (sanity check): {z.mean().item():.4f}")
print(f"Time for 5 GPU matmuls: {end - start:.4f} seconds")
print(f"Average per matmul: {(end - start) / 5:.4f} seconds")

print("\nTorch + Vision CUDA TEST PASSED")
