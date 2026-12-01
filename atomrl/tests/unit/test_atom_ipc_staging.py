# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM's colocated IPC weight sync stages oversized tensors in the receiver.

ATOM's runner maps one staging buffer on the first bucket and keeps that mapping
to the last, so the receiver sizes the buffer (``atom_cfg.ipc_staging_mb``). The
sender streams a plain bucket and never reads its weight stream more than once.
"""

from __future__ import annotations

import sys
import types

import pytest
import torch
from atomrl.engine.inference import atom_ray_server
from atomrl.engine.inference.bucketed_weight_transfer import BucketedWeightSender

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


class ScriptedSocket:
    """A REP socket that hands out scripted messages and counts the acks."""

    def __init__(self, messages):
        self.messages = list(messages)
        self.sent = []

    def setsockopt(self, *a):
        pass

    def connect(self, *a):
        pass

    def recv_pyobj(self):
        return self.messages.pop(0)

    def send(self, payload):
        self.sent.append(payload)

    def close(self):
        pass


class FakeContext:
    socket_to_use: ScriptedSocket

    def socket(self, kind):
        return FakeContext.socket_to_use

    def term(self):
        pass


class FakeEngine:
    """Reads the weight stream the way ATOM's runner does, and keeps the bytes."""

    def __init__(self):
        self.received = {}

    def load_weights(self, weights, **kwargs):
        for name, tensor in weights:
            self.received[name] = tensor.detach().cpu().clone()


def _server(monkeypatch, staging_bytes, messages, shared):
    fake_mod = types.ModuleType("atom.rollout.weight_sync")
    fake_mod.rebuild_ipc_handle = lambda handle, device_id=0: handle
    monkeypatch.setitem(sys.modules, "atom.rollout.weight_sync", fake_mod)
    FakeContext.socket_to_use = ScriptedSocket([shared, *messages])
    monkeypatch.setattr(atom_ray_server.zmq, "Context", FakeContext)
    server = object.__new__(atom_ray_server.ATOMRayServer)
    server.engine_kwargs = {"tensor_parallel_size": 1, "data_parallel_size": 1}
    server.ipc_staging_bytes = staging_bytes
    server.replica_rank = 0
    server.engine = FakeEngine()
    return server


def _bucket(tensors, is_last, direct=()):
    meta, offset = {}, 0
    for name, t in tensors.items():
        meta[name] = {
            "shape": tuple(t.shape),
            "dtype": t.dtype,
            "offset": offset,
            "handle": t if name in direct else None,
        }
        offset += t.numel() * t.element_size()
    return {"bucket_meta": meta, "is_last": is_last}


@needs_gpu
def test_staging_holds_a_tensor_larger_than_the_sender_bucket(monkeypatch):
    small = torch.arange(1024, dtype=torch.uint8).cuda()
    big = (torch.arange(512 << 10) % 251).to(torch.uint8).cuda()
    shared = torch.zeros(64 << 10, dtype=torch.uint8, device="cuda")
    shared[: small.numel()] = small
    messages = [
        _bucket({"small": small}, is_last=False),
        _bucket({"big": big}, is_last=True, direct=("big",)),
    ]
    server = _server(monkeypatch, 1 << 20, messages, shared)

    server._update_weights_from_ipc_sync()

    assert torch.equal(server.engine.received["small"], small.cpu())
    assert torch.equal(server.engine.received["big"], big.cpu())


@needs_gpu
def test_tensor_larger_than_staging_after_the_first_bucket_is_refused(monkeypatch):
    small = torch.arange(1024, dtype=torch.uint8).cuda()
    big = torch.ones(512 << 10, dtype=torch.uint8, device="cuda")
    shared = torch.zeros(64 << 10, dtype=torch.uint8, device="cuda")
    messages = [
        _bucket({"small": small}, is_last=False),
        _bucket({"big": big}, is_last=True, direct=("big",)),
    ]
    server = _server(monkeypatch, 64 << 10, messages, shared)

    with pytest.raises(RuntimeError, match="ipc_staging_mb"):
        server._update_weights_from_ipc_sync()


def test_the_sender_bucket_is_the_configured_size():
    sender = BucketedWeightSender(
        zmq_handle="ipc:///tmp/unused", bucket_size_mb=64, double_buffer=False
    )
    assert sender.bucket_size == 64 << 20
    assert "min_bucket_bytes" not in BucketedWeightSender.__init__.__code__.co_varnames


def test_the_staging_size_defaults_to_2048_mb():
    from atomrl.core.config import AtomConfig

    assert AtomConfig().ipc_staging_mb == 2048


def test_a_one_shot_stream_is_sent_whole_with_the_configured_bucket(monkeypatch):
    """The Megatron-native engine's weights are a generator that can be read once.

    Nothing may iterate it before the sender does: on main a sizing pass drained
    it, the sender got an empty stream, and ATOM (which had dropped its own
    weights for the update) generated from freed memory.
    """
    import ray
    from atomrl.engine.inference import bucketed_weight_transfer as bwt
    from atomrl.workers.actor_worker import AtomActorWorker

    names = ["a", "b", "c"]
    reads = {"streams": 0}

    def one_shot():
        reads["streams"] += 1
        for n in names:
            yield n, torch.ones(4, dtype=torch.bfloat16)

    stream = one_shot()
    sent, built = [], {}

    class FakeSender:
        def __init__(self, **kwargs):
            built.update(kwargs)
            self.stats = {}

        async def async_send_weights(self, weights):
            sent.extend(name for name, _ in weights)

    monkeypatch.setattr(bwt, "BucketedWeightSender", FakeSender)
    monkeypatch.setattr(
        ray,
        "get_runtime_context",
        lambda: types.SimpleNamespace(get_job_id=lambda: "j"),
    )
    worker = object.__new__(AtomActorWorker)
    worker.rank = 0
    worker._peak_carry_alloc = worker._peak_carry_reserved = 0.0
    worker.config = {"policy": {"generation_backend": "atom"}}
    worker._engine = types.SimpleNamespace(
        get_per_tensor_param=lambda stack_experts=True: (stream, None)
    )

    worker.update_weights_ipc_send(bucket_size_mb=64)

    assert sent == names
    assert built["bucket_size_mb"] == 64
    assert "min_bucket_bytes" not in built
