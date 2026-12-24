"""Screen on training scenes, then test the same hypotheses on validation scenes."""

import csv
import json
from collections import Counter
from functools import lru_cache
from math import comb
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor
from tqdm import tqdm

from .atlas import scene_index

STATUS = ("inactive", "insufficient_evidence", "unexplained", "geometry", "context")
REFERENCE = "Contesto · riferimento A"


def properties(pairs: dict[str, Tensor]) -> dict[str, Tensor]:
    """Fixed binary labels from GT only. A camera displacement is expressed in A."""
    angle = pairs["gt.rotation_deg"]
    distance = pairs["gt.baseline"]
    epi, spread = pairs["gt.epipolar_deg"], pairs["gt.dispersion"]
    parallel = spread <= 0.25
    labels = {
        "Rotazione < 15°": angle < 15, "Rotazione ≥ 90°": angle >= 90,
        "Distanza < 0.5": distance < 0.5, "Distanza 0.5–1.5": (distance >= 0.5) & (distance < 1.5),
        "Distanza ≥ 1.5": distance >= 1.5,
        "Epipolari orizzontali": parallel & ((epi <= 15) | (epi >= 165)),
        "Epipolari verticali": parallel & ((epi - 90).abs() <= 15),
        "Epipolari diagonali": parallel & ((epi % 90 - 45).abs() <= 15),
        "Epipolari disperse": spread >= 0.5,
        "FoV X ≥ 60°": pairs["gt.fov_deg"][:, 0] >= 60,
        "Variazione FoV X ≥ 1°": pairs["gt.delta_fov_deg"][:, 0].abs() >= 1,
    }
    for component, names in zip(pairs["gt.direction"].T, [
        ("Destra", "Sinistra", "Asse X"), ("Basso", "Alto", "Asse Y"), ("Avanti", "Indietro", "Asse Z")
    ]):
        labels[names[0]] = component >= 0.8
        labels[names[1]] = component <= -0.8
        labels[names[2]] = component.abs() >= 0.8

    # Orientation of camera B in A, decomposed as Ry(yaw) Rx(pitch) Rz(roll).
    r = pairs["gt.rotation"].mT
    pitch = (-r[:, 1, 2]).clamp(-1, 1).asin()
    yaw = torch.atan2(r[:, 0, 2], r[:, 2, 2])
    roll = torch.atan2(r[:, 1, 0], r[:, 1, 1])
    for name, value in [("Yaw", yaw), ("Pitch", pitch), ("Roll", roll)]:
        labels[f"{name} ≥ 15°"] = value.rad2deg() >= 15
        labels[f"{name} ≤ −15°"] = value.rad2deg() <= -15

    sizes = pairs["scene_id"].bincount()
    position = pairs["frame_index"] / sizes[pairs["scene_id"]]
    labels["Contesto · primo quarto"] = position <= 0.25
    labels["Contesto · ultimo quarto"] = position > 0.75
    return labels


def design(root: Path, split: str):
    """Precompute per-scene contrasts shared by all checkpoints."""
    pairs = load_file(root / "pairs" / f"{split}.safetensors")
    labels = properties(pairs)
    matrix = torch.stack(list(labels.values()), 1)
    # A degenerate baseline has no direction or epipolar geometry.
    valid = pairs["gt.direction"].isfinite().all(1) & pairs["gt.epipolar_deg"].isfinite()
    datasets = [s["dataset"] for s in scene_index(root)[split]]
    groups = sorted(set(datasets))
    names = [*labels, REFERENCE, *(f"Dataset · {d}" for d in groups)]
    membership = torch.tensor([[d == name for name in groups] for d in datasets])
    blocks = []
    for rows in torch.arange(len(matrix)).split(pairs["scene_id"].bincount().tolist()):
        keep = valid[rows]
        y = matrix[rows[keep]].float()
        pos = y.sum(0)
        neg = len(y) - pos
        # Each eligible scene gets equal weight regardless of its length.
        eligible = (pos >= 3) & (neg >= 3)
        blocks.append((rows, keep, y, (2 * pos * neg).clamp_min(1), eligible))
    return names, blocks, membership


def centered_ranks(x: Tensor) -> Tensor:
    """Twice the centered midranks, including ties at zero, independently per row."""
    values, order = x.sort(dim=1)
    ranks = torch.arange(x.shape[1])
    # Average the first and last rank of each tie block before undoing the sort.
    change = values[:, 1:] != values[:, :-1]
    first = torch.zeros_like(order)
    first[:, 1:] = change * ranks[1:]
    last = torch.full_like(order, x.shape[1] - 1)
    last[:, :-1] = torch.where(change, ranks[:-1], x.shape[1] - 1)
    mid = first.cummax(1).values + last.flip(1).cummin(1).values.flip(1) - (x.shape[1] - 1)
    return torch.empty_like(x).scatter_(1, order, mid.float())


@lru_cache
def _sign_table(n: int) -> Tensor:
    """One-sided exact sign test on independent non-tied scenes."""
    table = torch.ones(n + 1, n + 1, dtype=torch.float64)
    for count in range(1, n + 1):
        tail = 0
        for wins in range(count, 0, -1):
            tail += comb(count, wins)
            table[count, wins] = tail / 2**count
    return table


@lru_cache
def _fisher_table(n: int, inside: int) -> Tensor:
    """One-sided hypergeometric tails for overrepresentation in a dataset."""
    table = torch.ones(n + 1, inside + 1, dtype=torch.float64)
    for total in range(n + 1):
        tail = 0
        for hits in range(min(total, inside), 0, -1):
            tail += comb(inside, hits) * comb(n - inside, total - hits)
            table[total, hits] = tail / comb(n, total)
    return table


def score(data: dict, selected: Tensor, blocks: list, membership: Tensor, threshold=None):
    """Compute scene-averaged AUROCs and the direction of each scene's effect."""
    n, m = len(selected), len(blocks)
    # Densify only latents observed in at least one split, one checkpoint at a time.
    rows = torch.full_like(data["frequency"], -1, dtype=torch.long)
    rows[selected] = torch.arange(n)
    codes = torch.zeros(n, sum(len(b[0]) for b in blocks))
    refs = torch.zeros(n, m)
    for x, prefix, key in [(codes, "", "pair_ids"), (refs, "reference_", "reference_ids")]:
        features = rows.repeat_interleave(data[prefix + "offsets"].diff())
        x[features, data[key]] = data[prefix + "activations"]

    effects = torch.zeros(m, n, blocks[0][2].shape[1] + 1)
    rates = torch.zeros(n, m)
    for s, (ids, valid, labels, denom, eligible) in enumerate(blocks):
        x = codes[:, ids[0]:ids[-1] + 1]
        rates[:, s] = (x > 0).float().mean(1)
        # Reference vs all other views. Equal activations count as half a win.
        a = refs[:, s:s+1]
        effects[s, :, -1] = ((a > x).float() - (a < x).float()).mean(1) / 2
        if eligible.any():
            active = x.amax(1) > 0
            ranks = centered_ranks(x[active][:, valid])
            # Mann–Whitney identity: centered rank sum / (2 P N) = AUC - 0.5.
            effects[s, active, :-1] = (ranks @ labels) / denom * eligible
    support = torch.cat([torch.stack([b[-1] for b in blocks]).sum(0), torch.tensor([m])])
    auc = 0.5 + effects.sum(0) / support
    informative = (effects != 0).sum(0)
    p = _sign_table(m)[informative, (effects > 0).sum(0)] if threshold is not None else None

    # Dataset identity is constant within a scene. Compare scene firing rates
    # above the training median against the remaining datasets, once per scene.
    if threshold is None:
        threshold = rates.median(1).values
    high = rates > threshold[:, None]
    hits = high.float() @ membership.float()
    inside = membership.sum(0)
    total = high.sum(1)
    dataset_auc = 0.5 + 0.5 * (hits / inside - (total[:, None] - hits) / (m - inside))
    coverage = torch.minimum(inside, m - inside).expand(n, -1)
    if p is not None:
        fisher = [_fisher_table(m, int(size))[total, col.long()] for size, col in zip(inside, hits.T)]
        p = torch.cat([p, torch.stack(fisher, 1)], 1)
    return torch.cat([auc, dataset_auc], 1), torch.cat([informative, coverage], 1), p, threshold


def adjust(p: Tensor) -> Tensor:
    """Benjamini–Hochberg correction across the full training shortlist."""
    values, order = p.sort()
    scaled = values * len(p) / torch.arange(1, len(p) + 1)
    return torch.empty_like(p).scatter_(0, order, scaled.flip(0).cummin(0).values.flip(0).clamp_max(1))


def _support(data: dict) -> Tensor:
    """Keep reference-only features without counting the same scene twice."""
    return torch.maximum(data["scene_count"], data["reference_offsets"].diff())


def analyze(root: Path, min_auc=0.65, min_scenes=5, fdr=0.05) -> None:
    """Score all runs together so each validation hypothesis is counted exactly once."""
    scenes = scene_index(root)
    if {s["path"] for s in scenes["train"]} & {s["path"] for s in scenes["validation"]}:
        raise ValueError("Train and validation scenes must be disjoint")
    train_names, train_blocks, train_sets = design(root, "train")
    names, val_blocks, val_sets = design(root, "validation")
    if names != train_names:
        raise ValueError("Both splits must cover the same datasets")
    runs = sorted(p.parent for p in (root / "VGGT").rglob("train.safetensors"))
    if not runs or not all((run / "validation.safetensors").exists() for run in runs):
        raise ValueError("Build train and validation for all SAEs before analyzing")
    results, tests = [], []
    for run in tqdm(runs, desc="Selectivity", unit="SAE"):
        train, val = (load_file(run / f"{s}.safetensors") for s in ("train", "validation"))
        a, b = _support(train), _support(val)
        ids = ((a + b) > 0).nonzero().flatten()
        t, nt, _, threshold = score(train, ids, train_blocks, train_sets)
        v, nv, p, _ = score(val, ids, val_blocks, val_sets, threshold)
        screen = (t >= min_auc) & (nt >= min_scenes) & (a[ids, None] >= min_scenes)
        tests.append(p[screen])
        status = torch.zeros_like(a, dtype=torch.int8)
        status[ids] = 1
        status[(a >= min_scenes) & (b >= min_scenes)] = 2
        results.append(dict(latent=ids, train_auc=t, validation_auc=v, train_support=nt.int(),
                            validation_support=nv.int(), status=status, screened=screen))

    # Do not filter by validation support or effect size until after correction.
    qvalues = adjust(torch.cat(tests)).split([len(p) for p in tests])
    context = torch.tensor([name.startswith(("Contesto", "Dataset")) for name in names])
    totals = Counter()
    meta = dict(properties=names, statuses=STATUS, min_auc=min_auc, min_scenes=min_scenes, fdr=fdr)
    report = root / "selectivity.csv"
    with report.with_suffix(".tmp").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["run", "latent", "property", "train_auc", "validation_auc", "train_support", "validation_support", "q"])
        for run, data, q in zip(runs, results, qvalues):
            ids, status = data["latent"], data["status"]
            corrected = torch.full_like(data["train_auc"], torch.nan)
            corrected[data.pop("screened")] = q.float()
            passed = (corrected <= fdr) & (data["validation_auc"] >= min_auc)
            passed &= (data["validation_support"] >= min_scenes) & (status[ids, None] == 2)
            status[ids[passed[:, context].any(1)]] = 4
            status[ids[passed[:, ~context].any(1)]] = 3
            totals.update(STATUS[i] for i in status.tolist())
            data.update(q=corrected, passed=passed)
            output = run / "selectivity.safetensors"
            save_file(data, output.with_suffix(".tmp"), metadata={"analysis": json.dumps(meta)})
            output.with_suffix(".tmp").replace(output)
            for i, j in passed.nonzero().tolist():
                writer.writerow([run.relative_to(root), int(ids[i]), names[j],
                                 *[data[key][i, j].item() for key in ("train_auc", "validation_auc",
                                                                      "train_support", "validation_support", "q")]])
    report.with_suffix(".tmp").replace(report)
    print(f"{sum(map(len, tests))} hypotheses tested · {report}")
    print(dict(totals))
