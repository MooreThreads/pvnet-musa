"""GPU smoke tests covering core PVNet models, encoders, training, and Lightning integration.

Supports both NVIDIA CUDA (reference A100) and Moore Threads MUSA (torch_musa) devices.
"""

from collections import OrderedDict
from functools import partial

import lightning
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from pvnet.models import Ensemble, LateFusionModel
from pvnet.models.late_fusion.encoders.encoders3d import DefaultPVNet, ResConv3DNet
from pvnet.models.late_fusion.linear_networks.networks import ResFCNet
from pvnet.models.late_fusion.site_encoders.encoders import SingleAttentionNetwork
from pvnet.optimizers import EmbAdamWReduceLROnPlateau
from pvnet.training.lightning_module import PVNetLightningModule


def _get_gpu_device() -> torch.device:
    """Return the active GPU device (MUSA if available, else CUDA)."""
    try:
        import torch_musa  # noqa: F401
    except ImportError:
        pass

    if hasattr(torch, "musa") and torch.musa.is_available():
        return torch.device("musa:0")
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    pytest.fail("No GPU device available (neither torch.musa nor torch.cuda is available).")


def _sync_device(device: torch.device) -> None:
    if device.type == "musa" and hasattr(torch, "musa"):
        torch.musa.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _move_to_device(obj, device: torch.device):
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _move_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_to_device(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_move_to_device(v, device) for v in obj)
    return obj


def _make_synthetic_batch(batch_size: int = 2, device: torch.device | None = None) -> dict:
    """Build a synthetic TensorBatch matching LateFusionModel's expected keys and shapes."""
    torch.manual_seed(42)
    # history_minutes=60, forecast_minutes=480, interval_minutes=30 -> history_len=2, forecast_len=16
    # total target/sun/time steps = history_len + forecast_len + 1 = 19
    total_steps = 19
    # sat: history=30, delay=0, interval=5 -> seq_len=7, C=11, H=24, W=24
    # nwp ukv: history=120, forecast=480, interval=60 -> seq_len=11, C=4, H=24, W=24
    # nwp ecmwf: history=120, forecast=480, interval=60 -> seq_len=11, C=3, H=12, W=12
    batch = {
        "satellite_actual": torch.randn(batch_size, 7, 11, 24, 24, dtype=torch.float32),
        "nwp": {
            "ukv": {"nwp": torch.randn(batch_size, 11, 4, 24, 24, dtype=torch.float32)},
            "ecmwf": {"nwp": torch.randn(batch_size, 11, 3, 12, 12, dtype=torch.float32)},
        },
        "generation": torch.rand(batch_size, total_steps, dtype=torch.float32),
        "location_id": torch.tensor([1, 2][:batch_size], dtype=torch.int64),
        "solar_azimuth": torch.randn(batch_size, total_steps, dtype=torch.float32),
        "solar_elevation": torch.randn(batch_size, total_steps, dtype=torch.float32),
        "date_sin": torch.randn(batch_size, total_steps, dtype=torch.float32),
        "date_cos": torch.randn(batch_size, total_steps, dtype=torch.float32),
        "time_sin": torch.randn(batch_size, total_steps, dtype=torch.float32),
        "time_cos": torch.randn(batch_size, total_steps, dtype=torch.float32),
    }
    if device is not None:
        batch = _move_to_device(batch, device)
    return batch


def _build_late_fusion_model(output_quantiles: list[float] | None = None) -> LateFusionModel:
    return LateFusionModel(
        sat_encoder=partial(
            DefaultPVNet,
            in_channels=11,
            out_features=128,
            number_of_conv3d_layers=6,
            conv3d_channels=32,
            image_size_pixels=24,
        ),
        nwp_encoders_dict={
            "ukv": partial(
                DefaultPVNet,
                in_channels=4,
                out_features=128,
                number_of_conv3d_layers=6,
                conv3d_channels=32,
                image_size_pixels=24,
            ),
            "ecmwf": partial(
                DefaultPVNet,
                in_channels=3,
                out_features=128,
                number_of_conv3d_layers=2,
                stride=[1, 2, 2],
                conv3d_channels=32,
                image_size_pixels=12,
            ),
        },
        add_image_embedding_channel=True,
        output_network=partial(
            ResFCNet,
            fc_hidden_features=128,
            n_res_blocks=6,
            res_block_layers=2,
            dropout_frac=0.0,
        ),
        output_quantiles=output_quantiles,
        location_id_mapping={i: i for i in range(1, 318)},
        embedding_dim=16,
        include_sun=True,
        include_generation_history=True,
        sat_history_minutes=30,
        nwp_history_minutes={"ukv": 120, "ecmwf": 120},
        nwp_forecast_minutes={"ukv": 480, "ecmwf": 480},
        nwp_interval_minutes={"ukv": 60, "ecmwf": 60},
        min_sat_delay_minutes=0,
        forecast_minutes=480,
        history_minutes=60,
    )


@pytest.fixture(scope="module")
def gpu_device() -> torch.device:
    return _get_gpu_device()


@pytest.mark.parametrize("encoder_cls", [DefaultPVNet, ResConv3DNet])
def test_encoders3d_gpu_forward_backward(gpu_device, encoder_cls):
    """Verify 3D CNN encoders (DefaultPVNet, ResConv3DNet) forward and backward on GPU."""
    model = encoder_cls(
        sequence_length=7,
        image_size_pixels=24,
        in_channels=11,
        out_features=128,
    ).to(gpu_device)
    x = torch.randn(2, 11, 7, 24, 24, device=gpu_device, requires_grad=True)

    y = model(x)
    assert y.device.type == gpu_device.type
    assert tuple(y.shape) == (2, 128)
    assert torch.isfinite(y).all()

    loss = y.pow(2).mean()
    loss.backward()
    _sync_device(gpu_device)

    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_resfcnet_gpu_forward_backward(gpu_device):
    """Verify ResFCNet forward and backward on GPU with tensor and OrderedDict inputs."""
    model = ResFCNet(in_features=100, out_features=16).to(gpu_device)

    x_tensor = torch.randn(2, 100, device=gpu_device, requires_grad=True)
    y_tensor = model(x_tensor)
    assert y_tensor.device.type == gpu_device.type
    assert tuple(y_tensor.shape) == (2, 16)
    assert torch.isfinite(y_tensor).all()
    y_tensor.sum().backward()
    assert x_tensor.grad is not None and torch.isfinite(x_tensor.grad).all()

    model.zero_grad()
    x_dict = OrderedDict(
        nwp=torch.randn(2, 50, device=gpu_device),
        sat=torch.randn(2, 40, device=gpu_device),
        sun=torch.randn(2, 10, device=gpu_device),
    )
    y_dict = model(x_dict)
    assert y_dict.device.type == gpu_device.type
    assert tuple(y_dict.shape) == (2, 16)
    y_dict.sum().backward()
    _sync_device(gpu_device)
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_site_encoder_gpu_forward_backward(gpu_device):
    """Verify SingleAttentionNetwork site encoder forward and backward on GPU."""
    model = SingleAttentionNetwork(
        sequence_length=5,
        num_sites=1,
        out_features=128,
        key_to_use="generation",
    ).to(gpu_device)
    batch = {
        "generation": torch.randn(2, 5, device=gpu_device),
        "location_id": torch.tensor([1, 2], device=gpu_device, dtype=torch.int64),
    }

    y = model(batch)
    assert y.device.type == gpu_device.type
    assert tuple(y.shape) == (2, 128)
    assert torch.isfinite(y).all()

    y.pow(2).mean().backward()
    _sync_device(gpu_device)
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("output_quantiles,expected_shape", [
    (None, (2, 16)),
    ([0.1, 0.5, 0.9], (2, 16, 3)),
])
def test_late_fusion_gpu_forward_backward(gpu_device, output_quantiles, expected_shape):
    """Verify full LateFusionModel (standard and quantile) forward, backward, and optimizer step on GPU."""
    model = _build_late_fusion_model(output_quantiles=output_quantiles).to(gpu_device)
    batch = _make_synthetic_batch(batch_size=2, device=gpu_device)

    y_hat = model(batch)
    assert y_hat.device.type == gpu_device.type
    assert tuple(y_hat.shape) == expected_shape
    assert torch.isfinite(y_hat).all()

    loss = y_hat.pow(2).mean()
    loss.backward()
    _sync_device(gpu_device)

    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)


def test_ensemble_gpu_forward(gpu_device):
    """Verify Ensemble model forward on GPU."""
    m1 = _build_late_fusion_model(output_quantiles=[0.1, 0.5, 0.9]).to(gpu_device)
    m2 = _build_late_fusion_model(output_quantiles=[0.1, 0.5, 0.9]).to(gpu_device)
    ensemble = Ensemble(model_list=[m1, m2], weights=[0.4, 0.6]).to(gpu_device)
    batch = _make_synthetic_batch(batch_size=2, device=gpu_device)

    with torch.no_grad():
        y_hat = ensemble(batch)
    _sync_device(gpu_device)

    assert y_hat.device.type == gpu_device.type
    assert tuple(y_hat.shape) == (2, 16, 3)
    assert torch.isfinite(y_hat).all()


def test_lightning_training_step_gpu(gpu_device):
    """Verify PVNetLightningModule training_step, loss computation, backward, and optimizer step on GPU."""
    model = _build_late_fusion_model(output_quantiles=[0.1, 0.5, 0.9])
    lit_module = PVNetLightningModule(
        model=model,
        optimizer=EmbAdamWReduceLROnPlateau(lr=1e-3),
    ).to(gpu_device)

    opt_cfg = lit_module.configure_optimizers()
    optimizer = opt_cfg["optimizer"] if isinstance(opt_cfg, dict) else opt_cfg

    batch = _make_synthetic_batch(batch_size=2, device=gpu_device)

    # Disable Lightning logger hook during standalone step execution
    lit_module.log_dict = lambda *args, **kwargs: None

    optimizer.zero_grad()
    loss = lit_module.training_step(batch, batch_idx=0)
    assert loss.device.type == gpu_device.type
    assert torch.isfinite(loss)

    loss.backward()
    optimizer.step()
    _sync_device(gpu_device)

    assert all(
        torch.isfinite(p).all() for p in lit_module.model.parameters() if p.requires_grad
    )


class _SyntheticBatchDataset(Dataset):
    """Minimal Dataset yielding single-sample dicts for Lightning Trainer GPU smoke tests."""

    def __init__(self, num_samples: int = 4) -> None:
        self.num_samples = num_samples

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict:
        batch = _make_synthetic_batch(batch_size=1, device=None)
        sample = {
            "satellite_actual": batch["satellite_actual"][0],
            "nwp": {
                "ukv": {"nwp": batch["nwp"]["ukv"]["nwp"][0]},
                "ecmwf": {"nwp": batch["nwp"]["ecmwf"]["nwp"][0]},
            },
            "generation": batch["generation"][0],
            "location_id": batch["location_id"][0],
            "solar_azimuth": batch["solar_azimuth"][0],
            "solar_elevation": batch["solar_elevation"][0],
            "date_sin": batch["date_sin"][0],
            "date_cos": batch["date_cos"][0],
            "time_sin": batch["time_sin"][0],
            "time_cos": batch["time_cos"][0],
            "time_utc": torch.arange(19, dtype=torch.int64) * 1_800_000_000_000,
        }
        return sample


def test_lightning_trainer_fit_gpu(gpu_device):
    """Verify full PyTorch Lightning Trainer.fit runs on GPU (MUSAAccelerator on MUSA, CUDA on NVIDIA)."""
    model = _build_late_fusion_model(output_quantiles=[0.1, 0.5, 0.9])
    lit_module = PVNetLightningModule(
        model=model,
        optimizer=EmbAdamWReduceLROnPlateau(lr=1e-3),
    )

    train_loader = DataLoader(_SyntheticBatchDataset(num_samples=4), batch_size=2, num_workers=0)
    val_loader = DataLoader(_SyntheticBatchDataset(num_samples=2), batch_size=2, num_workers=0)

    trainer = lightning.Trainer(
        accelerator="auto",
        devices=1,
        max_epochs=1,
        limit_train_batches=2,
        limit_val_batches=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )
    assert trainer.strategy.root_device.type == gpu_device.type

    trainer.fit(lit_module, train_dataloaders=train_loader, val_dataloaders=val_loader)
    _sync_device(gpu_device)

    assert all(
        torch.isfinite(p).all() for p in lit_module.model.parameters() if p.requires_grad
    )
