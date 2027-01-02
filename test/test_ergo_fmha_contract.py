"""Exercise the Python launch ABI without a CUDA device or any upstream edits."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

SPEC = importlib.util.spec_from_file_location(
    "ergo_fmha",
    Path(__file__).resolve().parents[1] / "sgl_nvidia_mega/ergo/fmha/__init__.py",
)
fmha = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fmha)


class TestDecodeContract(unittest.TestCase):
    def test_per_launch_sms(self):
        torch = SimpleNamespace(bfloat16="bf16", float8_e4m3fn="e4m3")
        op = Mock()
        fi = SimpleNamespace(
            _get_trtllm_gen_bmm1_scale_arg=Mock(return_value=1.0),
            _resolve_trtllm_gen_multi_ctas_kv_counter_buffer=Mock(
                return_value="counter"
            ),
            device_support_pdl=Mock(return_value=True),
            get_device_sm_count=Mock(return_value=148),
            get_trtllm_gen_fmha_module=Mock(return_value=op),
        )
        query = SimpleNamespace(
            dtype="bf16", device=0, shape=(12, 8, 128), size=(12, 8, 128).__getitem__
        )
        workspace = SimpleNamespace(numel=lambda: 512, element_size=lambda: 4)
        for dtype, mode, transform in (("bf16", None, 0), ("e4m3", "k_only", 1)):
            k = SimpleNamespace(dtype=dtype)
            with (
                patch.dict(sys.modules, {"torch": torch, "flashinfer.decode": fi}),
                patch.object(fmha, "_module", return_value=op),
            ):
                for budget in (384, None):
                    before = fi.get_device_sm_count.call_count
                    out = fmha.decode(
                        query=query,
                        kv_cache=(k, k),
                        workspace_buffer=workspace,
                        block_tables=None,
                        seq_lens=None,
                        max_seq_len=4096,
                        bmm1_scale=1.0,
                        bmm2_scale=1.0,
                        window_left=-1,
                        out=query,
                        bf16q_fp8kv_transform_mode=mode,
                        split_sm_count=budget,
                    )
                    self.assertIs(out, query)
                    self.assertEqual(
                        fi.get_device_sm_count.call_count - before, int(budget is None)
                    )
                    counters = fi._resolve_trtllm_gen_multi_ctas_kv_counter_buffer.call_args.args
                    args = op.trtllm_paged_attention_decode.call_args.args
                    self.assertEqual(
                        (counters[3], args[19]), (budget or 148, budget or 148)
                    )
                    self.assertEqual((args[-2], args[-1]), (transform, None))
        self.assertEqual(fi.get_trtllm_gen_fmha_module.call_count, 2)


if __name__ == "__main__":
    unittest.main()
