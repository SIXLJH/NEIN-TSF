"""Runtime metadata."""
def runtime_info(device):
    import torch
    device=torch.device(device)
    return dict(actual_device=str(device),torch_version=str(torch.__version__),cuda_build=str(torch.version.cuda),
                gpu_name=torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU')
