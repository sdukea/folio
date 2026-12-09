import json

import pytest

from folio.model.config import tiny_config
from folio.quality.report import (
    GIB,
    build_quality,
    bytes_per_token,
    main,
    quality_table,
    users_that_fit,
)

QWEN = {  # the fields bytes_per_token reads, from models/Qwen2.5-0.5B-Instruct/config.json
    "hidden_size": 896,
    "num_attention_heads": 14,
    "num_hidden_layers": 24,
    "num_key_value_heads": 2,
}


def run(kv_dtype: str, ppl: float, calibrated: bool = False) -> dict:
    return {"kv_dtype": kv_dtype, "calibrated": calibrated, "perplexity": ppl,
            "tokens_scored": 1792, "window": 512}  # fmt: skip


def test_qwen_bytes_per_token():
    assert [bytes_per_token(QWEN, d) for d in ("auto", "int8", "int4")] == [12_288, 6_336, 3_456]


def test_tiny_int4_uses_one_group_per_head():
    cfg = tiny_config()  # head_dim 16: one group of 16, as Int4PagedKVPool chooses
    tiny = {k: getattr(cfg, k) for k in QWEN}
    heads = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads
    assert bytes_per_token(tiny, "int4") == heads * (16 // 2 + 2)


def test_users_count_whole_blocks():
    # 1 GiB / (16 x 12,288 B) = 5,461 blocks; a 1,024-token user needs 64 of them
    assert users_that_fit(GIB, 12_288, 1024) == 85
    assert users_that_fit(GIB, 12_288, 1025) == 84  # 65 blocks: the 1,025th token needs a block


def test_build_quality_rows():
    doc = build_quality([run("auto", 20.0), run("int8", 21.0, True)], QWEN, GIB, 1024, "test")
    fp, q = doc["rows"]
    assert fp["kv_dtype"] == "fp16" and fp["change_pct"] == 0
    assert q["change_pct"] == pytest.approx(5.0) and q["calibrated"]
    assert q["users"] > fp["users"]


def test_needs_an_unquantized_row():
    with pytest.raises(ValueError, match="FP16"):
        build_quality([run("int8", 21.0)], QWEN, GIB, 1024, "test")


def test_table_text():
    doc = build_quality([run("auto", 20.0), run("int4", 25.0, True)], QWEN, GIB, 1024, "T4")
    table = quality_table(doc)
    assert "| Unquantized | 20.00 | — | 12,288 | 85 |" in table
    assert "| INT4, calibrated keys | 25.00 | +25.0% | 3,456 |" in table


def test_main_writes_json_and_readme(tmp_path):
    runs = tmp_path / "ppl.jsonl"
    runs.write_text("\n".join(json.dumps(r) for r in (run("auto", 20.0), run("int8", 20.2))))
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(QWEN))
    readme = tmp_path / "README.md"
    readme.write_text("x\n<!-- quality-table:start -->\nold\n<!-- quality-table:end -->\n")
    out = tmp_path / "quality.json"
    main([str(runs), "--config", str(cfg), "--device", "T4", "--out", str(out),
          "--readme", str(readme)])  # fmt: skip
    assert json.loads(out.read_text())["schema"] == "folio.quality/v1"
    assert "old" not in readme.read_text() and "| INT8 | 20.20 | +1.0%" in readme.read_text()
