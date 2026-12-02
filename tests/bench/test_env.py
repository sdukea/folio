import json

import torch

from folio.bench.env import environment

REQUIRED = {"host", "platform", "python", "torch", "transformers", "device", "gpu_memory_bytes"}


def test_environment_has_required_keys():
    assert REQUIRED <= environment().keys()


def test_environment_is_json_serializable():
    json.dumps(environment())


def test_device_matches_hardware():
    device = environment()["device"]
    if torch.cuda.is_available():
        assert device == "cuda"
    else:
        assert device in {"cpu", "mps"}
