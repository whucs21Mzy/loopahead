"""One task-owned asynchronous upload for small immutable tree metadata.

Keep the pinned host owner with the pending tree until consumption. There is
no reusable host slot to synchronize, and no change to IDs or tree ordering.
"""
import torch


def upload_cpu_tensors(tensors, device):
    """Return typed device views and their (pinned-host, device) owners.

    Alignment is explicit because the packet mixes int64 IDs/positions and
    int32 path indices. CPU destination is supported for layout unit tests.
    """
    device = torch.device(device)
    offsets, total = [], 0
    for tensor in tensors:
        if tensor.device.type != 'cpu' or not tensor.is_contiguous():
            raise ValueError('tree upload sources must be contiguous CPU tensors')
        alignment = max(8, tensor.element_size())
        total = (total + alignment - 1) // alignment * alignment
        offsets.append(total)
        total += tensor.numel() * tensor.element_size()
    host = torch.empty(total, dtype=torch.uint8, pin_memory=device.type == 'cuda')
    target = torch.empty(total, dtype=torch.uint8, device=device)
    views = []
    for offset, tensor in zip(offsets, tensors, strict=True):
        end = offset + tensor.numel() * tensor.element_size()
        host[offset:end].view(tensor.dtype).view(tensor.shape).copy_(tensor)
        views.append(target[offset:end].view(tensor.dtype).view(tensor.shape))
    target.copy_(host, non_blocking=True)
    return tuple(views), (host, target)
