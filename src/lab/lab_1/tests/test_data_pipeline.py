
from pathlib import Path

import torch
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[4]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "fashionmnist_processed.pt"


@pytest.fixture(scope="module")
def du_lieu():
    assert DATA_PATH.exists(), f"Không tìm thấy file dữ liệu: {DATA_PATH}"
    return torch.load(DATA_PATH, map_location="cpu", weights_only=True)


def test_cau_truc_tensor(du_lieu):
    kich_thuoc = {
        "X_train": (48000, 784),
        "y_train": (48000,),
        "X_val": (12000, 784),
        "y_val": (12000,),
        "X_test": (10000, 784),
        "y_test": (10000,),
        "train_idx": (48000,),
        "val_idx": (12000,),
    }

    for ten, shape in kich_thuoc.items():
        assert ten in du_lieu
        assert tuple(du_lieu[ten].shape) == shape


def test_kieu_du_lieu(du_lieu):
    for ten in ["X_train", "X_val", "X_test"]:
        assert du_lieu[ten].dtype == torch.float32

    for ten in ["y_train", "y_val", "y_test", "train_idx", "val_idx"]:
        assert du_lieu[ten].dtype == torch.int64


def test_gia_tri_dau_vao(du_lieu):
    for ten in ["X_train", "X_val", "X_test"]:
        x = du_lieu[ten]
        assert torch.isfinite(x).all()
        assert x.min() >= 0
        assert x.max() <= 1


def test_nhan_hop_le(du_lieu):
    for ten in ["y_train", "y_val", "y_test"]:
        y = du_lieu[ten]
        assert y.min() >= 0
        assert y.max() <= 9


def test_class_mapping(du_lieu):
    expected = {
        0: "T-shirt/top",
        1: "Trouser",
        2: "Pullover",
        3: "Dress",
        4: "Coat",
        5: "Sandal",
        6: "Shirt",
        7: "Sneaker",
        8: "Bag",
        9: "Ankle boot",
    }

    assert du_lieu["class_mapping"] == expected
    assert du_lieu["num_classes"] == 10
    assert du_lieu["input_dim"] == 784


def test_chia_chi_so_khong_trung_lap(du_lieu):
    train_idx = du_lieu["train_idx"]
    val_idx = du_lieu["val_idx"]

    assert train_idx.unique().numel() == 48000
    assert val_idx.unique().numel() == 12000

    assert train_idx.min() >= 0
    assert val_idx.min() >= 0
    assert train_idx.max() < 60000
    assert val_idx.max() < 60000

    assert len(set(train_idx.tolist()) & set(val_idx.tolist())) == 0

    tat_ca_chi_so = torch.sort(
        torch.cat([train_idx, val_idx])
    ).values

    assert torch.equal(
        tat_ca_chi_so,
        torch.arange(60000, dtype=torch.int64),
    )


def test_thong_tin_tien_xu_ly(du_lieu):
    assert du_lieu["random_state"] == 42
    assert du_lieu["normalization"] == (
        "pixel / 255.0 (linear scaling, no mean/std learned from data)"
    )
