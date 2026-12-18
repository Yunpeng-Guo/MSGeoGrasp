"""Checkpoint identity and device transfers."""

MS_EPOCHS = 10
FINAL_EPOCH = 18
CAMERAS = ("realsense", "kinect")
SPLITS = ("seen", "similar", "novel")


def check_checkpoint(state, camera):
    epoch = state["epoch"]
    if not 1 <= epoch <= FINAL_EPOCH:
        raise ValueError(f"Unexpected epoch {epoch}")
    for key, expected in (("camera", camera), ("variant", "msgeo" if epoch > MS_EPOCHS else "ms")):
        if state.get(key) != expected:
            raise ValueError(f"Wrong checkpoint {key}: expected {expected}")


def load_weights(model, path, camera):
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    check_checkpoint(checkpoint, camera)
    if checkpoint["epoch"] <= MS_EPOCHS:
        raise ValueError("Use a geometry checkpoint (epochs 11-18) or exported weights")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return checkpoint["epoch"]


def to_cuda(batch):
    if isinstance(batch, dict):
        return {k: to_cuda(v) for k, v in batch.items()}
    if isinstance(batch, list):
        return [to_cuda(v) for v in batch]
    return batch.cuda()
