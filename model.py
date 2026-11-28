from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from pathlib import Path
import numpy as np
import torch
from torch import nn

from dynamics import TrajectoryDataset


class TIDeepONet(nn.Module):
    def __init__(
        self,
        branch_input_dim: int,
        trunk_input_dim: int,
        output_dim: int,
        width: int = 32,
    ) -> None:
        super().__init__()
        self.output_dim = output_dim
        self.branch = nn.Sequential(
            nn.Linear(branch_input_dim, width),
            nn.SiLU(),
            nn.Linear(width, width * output_dim),
        )
        self.trunk = nn.Sequential(
            nn.Linear(trunk_input_dim, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        self.bias = nn.Parameter(torch.zeros(output_dim))

    def forward(self, branch_inputs: torch.Tensor, trunk_inputs: torch.Tensor) -> torch.Tensor:
        branch = self.branch(branch_inputs).reshape(-1, self.output_dim, self.trunk[-1].out_features)
        trunk = self.trunk(trunk_inputs)
        return torch.einsum("bod,bd->bo", branch, trunk) / trunk.shape[-1] + self.bias


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 5
    batch_size: int = 32
    width: int = 32
    learning_rate: float = 1e-3
    validation_fraction: float = 0.25
    seed: int = 1234
    device: str = "auto"


@dataclass(frozen=True)
class TrainingResult:
    train_samples: int
    validation_samples: int
    train_loss: float
    validation_loss: float
    parameters: int
    device: str
    model_state: dict[str, torch.Tensor]


def resolve_device(requested: str) -> torch.device:
    if requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        if requested == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is not available")
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_model(dataset: TrajectoryDataset, config: TrainingConfig) -> TrainingResult:
    if config.epochs < 1 or config.batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = resolve_device(config.device)
    case_ids = np.unique(dataset.case_ids)
    shuffled_cases = np.random.default_rng(config.seed).permutation(case_ids)
    validation_case_count = max(1, int(len(case_ids) * config.validation_fraction))
    validation_cases = shuffled_cases[-validation_case_count:]
    train_cases = shuffled_cases[:-validation_case_count]
    validation = np.flatnonzero(np.isin(dataset.case_ids, validation_cases))
    train = np.flatnonzero(np.isin(dataset.case_ids, train_cases))
    branch = torch.from_numpy(dataset.branch_inputs)
    trunk = torch.from_numpy(dataset.trunk_inputs)
    targets = torch.from_numpy(dataset.targets)
    model = TIDeepONet(
        branch_input_dim=branch.shape[1],
        trunk_input_dim=trunk.shape[1],
        output_dim=targets.shape[1],
        width=config.width,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    loss_fn = nn.MSELoss()

    train_loss = 0.0
    for _ in range(config.epochs):
        model.train()
        order = np.random.default_rng(config.seed + _).permutation(train)
        weighted_loss = 0.0
        for start in range(0, len(order), config.batch_size):
            batch = order[start : start + config.batch_size]
            optimizer.zero_grad(set_to_none=True)
            prediction = model(branch[batch].to(device), trunk[batch].to(device))
            loss = loss_fn(prediction, targets[batch].to(device))
            loss.backward()
            optimizer.step()
            weighted_loss += float(loss.detach()) * len(batch)
        train_loss = weighted_loss / len(train)

    model.eval()
    with torch.inference_mode():
        validation_loss = float(
            loss_fn(model(branch[validation].to(device), trunk[validation].to(device)), targets[validation].to(device))
        )
    return TrainingResult(
        train_samples=len(train),
        validation_samples=len(validation),
        train_loss=train_loss,
        validation_loss=validation_loss,
        parameters=sum(parameter.numel() for parameter in model.parameters()),
        device=str(device),
        model_state={name: value.detach().cpu() for name, value in model.state_dict().items()},
    )


def save_checkpoint(
    dataset: TrajectoryDataset,
    config: TrainingConfig,
    result: TrainingResult,
    path: Path | str,
) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": asdict(config),
            "result": {
                "train_samples": result.train_samples,
                "validation_samples": result.validation_samples,
                "train_loss": result.train_loss,
                "validation_loss": result.validation_loss,
                "parameters": result.parameters,
                "device": result.device,
            },
            "model_state_dict": result.model_state,
            "dataset_shapes": {
                "branch_inputs": list(dataset.branch_inputs.shape),
                "trunk_inputs": list(dataset.trunk_inputs.shape),
                "targets": list(dataset.targets.shape),
                "case_ids": list(dataset.case_ids.shape),
            },
        },
        destination,
    )
    return destination
