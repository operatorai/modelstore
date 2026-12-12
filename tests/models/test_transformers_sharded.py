import sys
from types import SimpleNamespace
from unittest.mock import Mock

from modelstore.models.transformers import MODEL_DIRECTORY, TransformersManager


def test_load_selects_backend_for_sharded_pytorch_checkpoints(tmp_path, monkeypatch):
    model_dir = tmp_path / MODEL_DIRECTORY
    model_dir.mkdir()
    pytorch = Mock()
    tensorflow = Mock()
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoModel=pytorch,
            GPT2LMHeadModel=Mock(),
            TFAutoModel=tensorflow,
        ),
    )
    manager = TransformersManager()
    summary = Mock()
    summary.model_type.return_value.type = "BertModel"

    for filename in (
        "pytorch_model.bin",
        "pytorch_model.bin.index.json",
        "model.safetensors",
        "model.safetensors.index.json",
        "tf_model.h5",
    ):
        weight = model_dir / filename
        weight.touch()
        loaded, _ = manager.load(str(tmp_path), summary)
        expected = tensorflow if filename == "tf_model.h5" else pytorch
        assert loaded is expected.from_pretrained.return_value, filename
        weight.unlink()
