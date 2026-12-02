"""Linear correctness and cost-aware stop heads on saved pass states."""
import numpy as np
import torch
from torch import nn

from adaloop.core.controller.probe_gate import threshold_exits
from adaloop.core.signals.probe import auroc


def stop_labels(correct: np.ndarray, cost: np.ndarray, lam: float) -> np.ndarray:
    """Label a pass when its utility is at least as high as every later pass."""
    reward = correct - lam * cost
    labels = np.ones_like(reward, dtype=float)
    labels[:, :-1] = reward[:, :-1] >= np.maximum.accumulate(reward[:, :0:-1], axis=1)[:, ::-1] - 1e-12
    return labels


def fit_head(x: np.ndarray, y: np.ndarray, w: np.ndarray, x_val: np.ndarray, y_val: np.ndarray,
             w_val: np.ndarray, settings: dict) -> tuple[nn.Linear, np.ndarray, np.ndarray, list[dict]]:
    """Fit a weighted full-batch head and retain the lowest validation-loss epoch."""
    mean, std = x.mean(axis=0), x.std(axis=0)
    std = np.where(std > 1e-6, std, 1.0)
    train = torch.as_tensor((x - mean) / std, dtype=torch.float32)
    val = torch.as_tensor((x_val - mean) / std, dtype=torch.float32)
    targets = torch.as_tensor(y, dtype=torch.float32).reshape(-1)
    held = torch.as_tensor(y_val, dtype=torch.float32).reshape(-1)
    weights = torch.as_tensor(w, dtype=torch.float32).reshape(-1)
    held_weights = torch.as_tensor(w_val, dtype=torch.float32).reshape(-1)
    torch.manual_seed(settings["seed"])
    model = nn.Linear(train.shape[-1], 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    best_loss, best, rows = float("inf"), None, []
    for epoch in range(1, settings["epochs"] + 1):
        loss = (loss_fn(model(train).flatten(), targets) * weights).sum() / weights.sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            train_loss = (loss_fn(model(train).flatten(), targets) * weights).sum() / weights.sum()
            val_loss = (loss_fn(model(val).flatten(), held) * held_weights).sum() / held_weights.sum()
        rows.append({"epoch": epoch, "train_loss": float(train_loss), "val_loss": float(val_loss)})
        if float(val_loss) < best_loss:
            best_loss = float(val_loss)
            best = {name: value.detach().clone() for name, value in model.state_dict().items()}
    if best is None:
        raise ValueError("head training requires at least one epoch with finite validation loss")
    model.load_state_dict(best)
    return model, mean, std, rows


def head_probs(model: nn.Linear, mean: np.ndarray, std: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Predict sigmoid probabilities for each item's pass state."""
    with torch.no_grad():
        x = torch.as_tensor((h - mean) / std, dtype=torch.float32)
        return torch.sigmoid(model(x)).squeeze(-1).numpy()


def pick_threshold(p: np.ndarray, reward: np.ndarray, w: np.ndarray) -> float:
    """Choose the shared validation threshold with greatest weighted exit reward."""
    candidates = np.append(np.unique(np.quantile(p[:, :-1], np.linspace(0, 1, 51))), np.inf)
    values = []
    for tau in candidates:
        exits = threshold_exits(p, tau)
        values.append(np.average(reward[np.arange(len(exits)), exits], weights=w))
    return float(candidates[np.argmax(values)])


def stop_metrics(correct: np.ndarray, exits: np.ndarray) -> dict[str, float]:
    """Report mean passes and premature or unnecessary loop fractions."""
    picked = correct[np.arange(len(exits)), exits]
    passes = np.arange(correct.shape[1])[None, :]
    premature = (picked == 0) & ((passes > exits[:, None]) & (correct > 0)).any(axis=1)
    unneeded = ((passes < exits[:, None]) & (correct >= picked[:, None])).any(axis=1)
    return {"mean_passes": float(np.mean(exits + 1)), "premature_stop": float(premature.mean()),
            "unneeded_loop": float(unneeded.mean())}


def head_quality(p: np.ndarray, y: np.ndarray, w: np.ndarray, tau: float) -> dict[str, float]:
    """Pooled non-final-pass metrics: unweighted AUROC, weighted calibration, precision and recall."""
    probs, labels = p[:, :-1].ravel(), y[:, :-1].ravel()
    weights = np.repeat(w, p.shape[1] - 1).astype(float)
    auc = auroc(probs, labels)
    brier = float(np.average((probs - labels) ** 2, weights=weights))
    bins = np.minimum((probs * 10).astype(int), 9)
    ece = sum(weights[bins == i].sum() / weights.sum() *
              abs(np.average(probs[bins == i], weights=weights[bins == i]) -
                  np.average(labels[bins == i], weights=weights[bins == i]))
              for i in range(10) if (bins == i).any())
    positive = probs >= tau
    tp = weights[positive & (labels == 1)].sum()
    predicted, actual = weights[positive].sum(), weights[labels == 1].sum()
    return {"auroc": auc, "brier": brier, "ece": float(ece),
            "precision": float(tp / predicted) if predicted else float("nan"),
            "recall": float(tp / actual) if actual else float("nan")}
