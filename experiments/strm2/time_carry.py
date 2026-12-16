"""Time E3 training on the same Sudoku batches, excluding generation and evaluation."""

import csv
import json
import time
from pathlib import Path

import torch
import yaml

from looptab.config import ExperimentConfig
from looptab.data.dataset import make_loaders, make_splits
from looptab.run import _build_model, _git_sha
from looptab.train.loop import train, train_deep_supervision


def main():
    path = Path("configs/experiments/strm2_c_carry_controls.yaml")
    cfg = ExperimentConfig(**yaml.safe_load(path.read_text(encoding="utf8")))
    source = _git_sha()
    task, recipe = cfg.task, cfg.train
    torch.set_num_threads(recipe.num_threads)
    # One common fold. The number of clues changes input values but leaves all shapes fixed.
    seed = 0
    params = task.params | {"n_givens": 26}
    splits = make_splits(task.name, params, task.task_seed, task.train_sample_seed,
                         task.test_sample_seed, task.n_train, task.n_test, seed=seed)
    batches, _ = make_loaders(*splits, recipe.batch_size, device=recipe.device)

    def measure(arm, loader):
        torch.manual_seed(seed)
        model = _build_model(arm, 810, 9, 81).to(recipe.device)
        options = dict(epochs=1, lr=recipe.lr, weight_decay=recipe.weight_decay,
                       deep_supervision_weight=arm.deep_supervision_weight,
                       device=recipe.device, amp=recipe.amp)
        torch.cuda.synchronize()
        start = time.perf_counter()
        if arm.n_sup > 1:
            train_deep_supervision(model, loader, n_sup=arm.n_sup,
                                   carry=arm.n_sup_carry, **options)
        else:
            train(model, loader, microbatch_size=arm.microbatch_size, **options)
        torch.cuda.synchronize()
        return time.perf_counter() - start

    # Warm up each path. Rotate the order so each arm occupies every timing slot.
    for arm in cfg.arms:
        measure(arm, [next(iter(batches))])
    rows = []
    for i in range(len(cfg.arms)):
        for arm in cfg.arms[i:] + cfg.arms[:i]:
            seconds = measure(arm, batches)
            rows.append(dict(git_sha=source, seed=seed, repeat=i, arm=arm.label,
                             seconds_per_epoch=seconds))
            print(arm.label, seconds)
    prefix = Path(cfg.results_dir) / time.strftime("strm2_c_timing_%Y%m%dT%H%M%S")
    record = dict(git_sha=source, seed=seed, config=cfg.model_dump(), params=params,
                  epochs_per_repeat=1, metrics=rows, torch=torch.__version__,
                  gpu=torch.cuda.get_device_name())
    prefix.with_suffix(".json").write_text(json.dumps(record, indent=2), encoding="utf8")
    with prefix.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
