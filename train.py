"""Train MSGeoGrasp with the original 10 + 8 epoch schedule."""

import argparse
import math
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset.graspnet_dataset import GraspNetDataset, collate_fn
from models.economicgrasp import economicgrasp
from models.loss_economicgrasp import get_loss
from utils.protocol import CAMERAS, FINAL_EPOCH, MS_EPOCHS, check_checkpoint, to_cuda


def add_geometry(model):
    """Transfer all learned tensors and leave only the new projection at [I, 0]."""
    full = economicgrasp(geometry=True, is_training=True)
    missing, extra = full.load_state_dict(model.state_dict(), strict=False)
    if set(missing) != {"cy_group.geom_fc.weight", "cy_group.geom_fc.bias"} or extra:
        raise ValueError(f"Invalid stage transition: {missing=}, {extra=}")
    return full


def save_checkpoint(path, state):
    """Publish the completed file without replacing a previous epoch."""
    with NamedTemporaryFile(dir=path.parent) as tmp:
        torch.save(state, tmp)
        tmp.flush()
        path.hardlink_to(tmp.name)


def train_one_epoch(model, loader, optimizer, epoch, stop, log_string):
    stat_dict = {}
    batch_interval = 20
    batch_start = data_start = time.perf_counter()
    events = []
    for batch_idx, batch in enumerate(loader):
        batch = to_cuda(batch)
        data_time = time.perf_counter() - data_start
        stat_dict["C: Data Time"] = stat_dict.get("C: Data Time", 0) + data_time
        optimizer.zero_grad()
        start, forward, done = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        start.record()
        end_points = model(batch)
        forward.record()
        loss, end_points = get_loss(end_points)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at {epoch=} {batch_idx=}")
        loss.backward()
        optimizer.step()
        done.record()
        events.append((start, forward, done))
        for key, value in end_points.items():
            if key.startswith(("A: ", "B: ", "C: ", "D: ")):
                stat_dict[key] = stat_dict.get(key, 0) + value.detach()
        del end_points, loss, batch

        if (batch_idx + 1) % batch_interval == 0:
            done.synchronize()
            stat_dict["C: Model Time"] = sum(a.elapsed_time(b) for a, b, _ in events) / 1000
            stat_dict["C: Loss Time"] = sum(b.elapsed_time(c) for _, b, c in events) / 1000
            remain_batches = (stop - epoch) * len(loader) - batch_idx - 1
            batch_time = time.perf_counter() - batch_start
            stat_dict["C: Remain Time (h)"] = remain_batches * batch_time / 3600
            log_string(f" ---- epoch: {epoch},  batch: {batch_idx + 1} ----")
            for key in sorted(stat_dict):
                log_string(f"{key:<20}: {round(float(stat_dict[key]) / batch_interval, 4):0<8}")
            stat_dict.clear()
            events.clear()
            batch_start = time.perf_counter()
        data_start = time.perf_counter()


def train(args, log_string):
    state = None
    completed = 0
    if args.resume:
        state = torch.load(args.checkpoint_path, map_location="cpu", weights_only=True)
        check_checkpoint(state, args.camera)
        if "optimizer_state_dict" not in state:
            raise ValueError("Use a training .tar checkpoint to resume")
        completed = state["epoch"]
        if args.checkpoint_path.name != checkpoint_name(completed):
            raise ValueError("Checkpoint filename and epoch do not match")
    model = economicgrasp(geometry=completed > MS_EPOCHS, is_training=True)
    if state:
        model.load_state_dict(state["model_state_dict"], strict=True)
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        np.random.set_state(tuple(state["numpy_rng"]))
        log_string("-> loaded checkpoint %s (epoch: %d)" % (args.checkpoint_path, completed))

    if completed < FINAL_EPOCH:
        data = GraspNetDataset(
            args.dataset_root,
            camera=args.camera,
            split="train",
            num_points=20000,
            voxel_size=0.005,
            remove_outlier=True,
            augment=True,
        )
    for start, stop, batch_size, lr in ((0, MS_EPOCHS, 4, 0.001), (MS_EPOCHS, FINAL_EPOCH, 2, 0.0003)):
        if completed >= stop:
            continue
        if start and completed <= start:
            model = add_geometry(model.cpu())
        loader = DataLoader(data, batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=collate_fn)
        model.cuda().train()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        if state and completed > start:
            optimizer.load_state_dict(state["optimizer_state_dict"])
        state = None
        for epoch in range(max(start, completed), stop):
            rate = lr * (math.cos((epoch - start) / (stop - start) * math.pi) + 1) * 0.5
            for group in optimizer.param_groups:
                group["lr"] = rate
            log_string(f"**** EPOCH {epoch:<3} ****")
            log_string("Current learning rate: %f" % rate)
            train_one_epoch(model, loader, optimizer, epoch, stop, log_string)
            rng = list(np.random.get_state())
            rng[1] = rng[1].tolist()
            save_checkpoint(
                args.log_dir / checkpoint_name(epoch + 1),
                dict(
                    epoch=epoch + 1,
                    camera=args.camera,
                    variant="msgeo" if start else "ms",
                    optimizer_state_dict=optimizer.state_dict(),
                    model_state_dict=model.state_dict(),
                    torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(),
                    numpy_rng=rng,
                ),
            )
        del optimizer
    save_checkpoint(
        args.log_dir / f"{args.camera}_msgeo.pt",
        dict(
            camera=args.camera,
            variant="msgeo",
            epoch=FINAL_EPOCH,
            model_state_dict=model.cpu().state_dict(),
        ),
    )


def checkpoint_name(epoch):
    return f"msgeograsp_epoch{epoch:02d}.tar"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_root", "--dataset-root", required=True)
    parser.add_argument("--camera", choices=CAMERAS, required=True)
    parser.add_argument("--log_dir", "--output", type=Path, required=True)
    parser.add_argument("--checkpoint_path", "--checkpoint", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    existing = sorted(args.log_dir.glob("msgeograsp_epoch[0-9][0-9].tar"))
    if args.resume:
        if not args.checkpoint_path and not existing:
            parser.error("Specify --checkpoint_path or a log directory with a checkpoint")
        args.checkpoint_path = args.checkpoint_path or existing[-1]
        if existing and args.checkpoint_path.resolve() != existing[-1].resolve():
            parser.error("Use a new log directory to resume an earlier checkpoint")
        if (args.log_dir / f"{args.camera}_msgeo.pt").exists():
            parser.error("Training already completed in this directory")
    elif args.checkpoint_path:
        parser.error("--checkpoint_path requires --resume")
    if args.log_dir.exists() and any(args.log_dir.iterdir()) and not (args.resume and existing):
        parser.error("Use a new log directory or --resume")
    args.log_dir.mkdir(parents=True, exist_ok=True)
    with (args.log_dir / "log_train.txt").open("a", encoding="utf-8") as stream:
        print(args, file=stream, flush=True)

        def log_string(message):
            print(message, file=stream, flush=True)
            print(message, flush=True)

        train(args, log_string)


if __name__ == "__main__":
    main()
