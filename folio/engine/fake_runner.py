"""A deterministic stand-in for Track A's model, used until the real model lands (Week 5)."""

from __future__ import annotations

import time

from folio.interfaces import SchedulerOutput


class FakeModelRunner:
    """Implements ModelRunner. The next token is always (last token + 1) % vocab_size."""

    def __init__(
        self,
        vocab_size: int = 151_936,
        eos_token_id: int = 151_645,
        eos_after: dict[str, int] | None = None,
        prefill_s_per_token: float = 0.0,
        decode_s: float = 0.0,
        check_tables: bool = False,
        block_size: int = 16,
    ) -> None:
        self.vocab_size = vocab_size
        self.eos = eos_token_id
        self.eos_after = eos_after or {}  # request_id -> emit EOS as that output number
        self.prefill_s_per_token = prefill_s_per_token
        self.decode_s = decode_s
        self.history: list[SchedulerOutput] = []  # every call, for tests to inspect
        self.check_tables = check_tables  # assert each sequence's blocks cover its tokens
        self.block_size = block_size

    def execute(self, sched: SchedulerOutput) -> list[int]:
        """Return one new token per scheduled sequence, after an optional fake delay."""
        self.history.append(sched)
        if self.check_tables:
            for seq in sched.seqs:  # a real runner would write past its blocks here
                room = len(seq.block_table) * self.block_size
                assert room >= seq.num_tokens, (
                    f"{seq.request_id}: {seq.num_tokens} tokens, {room} slots"
                )
        if sched.is_prefill:
            time.sleep(self.prefill_s_per_token * sched.num_batched_tokens)
        else:
            time.sleep(self.decode_s)
        tokens = []
        for seq in sched.seqs:
            stop_at = self.eos_after.get(seq.request_id)
            if stop_at is not None and seq.num_output_tokens + 1 >= stop_at:
                tokens.append(self.eos)
            else:
                tokens.append((seq.all_token_ids[-1] + 1) % self.vocab_size)
        return tokens
