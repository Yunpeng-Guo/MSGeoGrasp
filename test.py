"""Evaluate a GraspNet split, smoke-test one frame or summarize three saved splits."""

import argparse
import time
from pathlib import Path

import numpy as np

from utils.protocol import CAMERAS, SPLITS


def metrics(values):
    a = np.asarray(values)
    if a.shape != (30, 256, 50, 6) or not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
        raise ValueError("Expected finite [0,1] accuracy of shape (30,256,50,6)")
    return dict(
        AP=float(a.mean() * 100), AP08=float(a[..., 3].mean() * 100), AP04=float(a[..., 1].mean() * 100)
    )


def summarize(directory):
    rows = []
    for split in SPLITS:
        folder = directory / split
        files = list(folder.glob(f"ap_*_{split}.npy"))
        legacy = folder / "accuracy.npy"
        if legacy.exists():
            files.append(legacy)
        if len(files) != 1:
            raise ValueError(f"Expected one accuracy array in {folder}")
        row = metrics(np.load(files[0], allow_pickle=False))
        print(split, row)
        rows.append(row)
    print("Overall", {k: np.mean([r[k] for r in rows]).item() for k in rows[0]})


def seed_worker(worker_id):
    np.random.seed((int(np.random.get_state()[1][0]) + worker_id) % 2**32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--summarize", type=Path, metavar="DIR", help="Read saved split scores without inference"
    )
    mode.add_argument("--dataset-root", "--dataset_root")
    parser.add_argument("--camera", choices=CAMERAS)
    parser.add_argument("--checkpoint", "--checkpoint_path", type=Path)
    parser.add_argument("--split", "--test_mode", choices=SPLITS)
    parser.add_argument("--output", "--save_dir", type=Path)
    parser.add_argument("--cd", action="store_true", help="Model-free collision threshold 0.01")
    parser.add_argument("--smoke", action="store_true", help="First frame only, no scoring")
    args = parser.parse_args()
    if args.summarize is not None:
        if any((args.camera, args.checkpoint, args.split, args.output, args.smoke, args.cd)):
            parser.error("--summarize takes only a results directory")
        return summarize(args.summarize)
    for name in ("camera", "checkpoint", "split", "output"):
        if getattr(args, name) is None:
            parser.error(f"--{name} is required for inference")
    evaluate(args)


def evaluate(args):
    import torch
    from graspnetAPI import GraspGroup, GraspNetEval
    from torch.utils.data import DataLoader, Subset

    from dataset.graspnet_dataset import GraspNetDataset, collate_fn
    from models.economicgrasp import economicgrasp, pred_decode
    from utils.collision_detector import ModelFreeCollisionDetector
    from utils.protocol import load_weights, to_cuda

    ds = GraspNetDataset(
        args.dataset_root,
        camera=args.camera,
        split="test_" + args.split,
        num_points=20000,
        remove_outlier=True,
        augment=False,
        load_label=False,
    )
    if len(ds) != 30 * 256:
        raise ValueError("Expected 30 complete scenes")
    loader = DataLoader(
        Subset(ds, [0]) if args.smoke else ds,
        batch_size=4,
        shuffle=False,
        num_workers=0 if args.smoke else 2,
        worker_init_fn=seed_worker,
        collate_fn=collate_fn,
    )
    net = economicgrasp(geometry=True, is_training=False)
    epoch = load_weights(net, args.checkpoint, args.camera)
    print("-> loaded checkpoint %s (epoch: %d)" % (args.checkpoint, epoch), flush=True)
    net.cuda().eval()
    args.output.mkdir(parents=True, exist_ok=False)
    index = 0
    if args.smoke:
        np.random.seed(101)
    batch_interval = 20
    tic = time.perf_counter()
    for batch_idx, batch in enumerate(loader):
        with torch.no_grad():
            preds = pred_decode(net(to_cuda(batch)))
        for pred in preds:
            arr = pred.cpu().numpy()
            if arr.shape != (1024, 17) or not np.isfinite(arr).all():
                raise ValueError(f"Invalid grasp tensor at frame {index}")
            grasps = GraspGroup(arr)
            if args.cd:
                cloud, _ = ds.get_data(index, return_raw_cloud=True)
                detector = ModelFreeCollisionDetector(cloud, voxel_size=0.005)
                grasps = grasps[~detector.detect(grasps, approach_dist=0.05, collision_thresh=0.01)]
            target = args.output / ds.scenename[index] / args.camera
            target.mkdir(parents=True, exist_ok=True)
            grasps.save_npy(str(target / f"{ds.frameid[index]:04d}.npy"))
            index += 1
        if batch_idx % batch_interval == 0:
            elapsed = time.perf_counter() - tic
            print(
                "Eval batch: %d, time: %fs" % (batch_idx, elapsed / (batch_interval if batch_idx else 1)),
                flush=True,
            )
            tic = time.perf_counter()
    if args.smoke:
        return
    if index != len(ds):
        raise RuntimeError("Incomplete predictions")
    evaluator = GraspNetEval(root=args.dataset_root, camera=args.camera, split="test")
    values, _ = getattr(evaluator, "eval_" + args.split)(str(args.output), proc=6)
    values = np.asarray(values)
    metrics(values)
    np.save(args.output / f"ap_{args.camera}_{args.split}.npy", values)
    print(f"{args.split} testing, AP 0.8={np.mean(values[..., 3])}, AP 0.4={np.mean(values[..., 1])}")


if __name__ == "__main__":
    main()
