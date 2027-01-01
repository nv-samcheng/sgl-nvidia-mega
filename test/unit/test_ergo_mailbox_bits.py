# SPDX-License-Identifier: Apache-2.0
"""Exercise the integer code in Ergo's CuTe BF16 publishers without a CUDA device."""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

ERGO = Path(__file__).resolve().parents[2] / "sgl_nvidia_mega/ergo"


def integer_helpers(path):
    # The scalar publisher and poll predicate use only integer operations.
    # Strip JIT decorators and supply the width casts and static loop iterator.
    symbols = {
        "Uint16": lambda v: v & 0xFFFF,
        "Uint32": lambda v: v & 0xFFFFFFFF,
        "cutlass": SimpleNamespace(range_constexpr=range),
    }
    tree = ast.parse(path.read_text(), filename=str(path))
    body = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in {"BF16_EMPTY", "BF16_EMPTY_PAIR"}:
                body.append(node)
        if isinstance(node, ast.FunctionDef) and node.name in {
            "escape_bf16_sentinel_u32",
            "fragment_has_bf16_sentinel",
        }:
            node.decorator_list.clear()
            body.append(node)
    tree.body = body
    exec(compile(tree, str(path), "exec"), symbols)
    return SimpleNamespace(**symbols)


class TestErgoMailboxBits(unittest.TestCase):
    def test_all_bf16_bits(self):
        """Cover both lanes, including subnormals, signed zeros, infinities and NaNs."""
        for package in ("tpx", "wtx"):
            with self.subTest(package=package):
                common = (
                    ERGO
                    / package
                    / "v/models/muse_spark/nvidia/specialized_decode/cutedsl/common"
                )
                p = integer_helpers(common / "primitives.py")
                encode = p.escape_bf16_sentinel_u32
                waiting = p.fragment_has_bf16_sentinel
                self.assertEqual(p.BF16_EMPTY, 0xFFFF)
                self.assertEqual(p.BF16_EMPTY_PAIR, 0xFFFFFFFF)
                self.assertTrue(waiting([p.BF16_EMPTY_PAIR] * 4))
                self.assertEqual(encode(p.BF16_EMPTY_PAIR), 0xFFFEFFFE)
                for bits in range(65536):
                    want = 0xFFFE if bits == 0xFFFF else bits
                    lo = encode(0x80000000 | bits)
                    hi = encode(bits << 16)
                    self.assertEqual(lo, 0x80000000 | want)
                    self.assertEqual(hi, want << 16)
                    self.assertFalse(waiting([lo, hi, lo, hi]))
                # A partial write must never look ready, regardless of the missing lane.
                for lane in range(8):
                    frag = [0x80008000] * 4
                    frag[lane // 2] |= p.BF16_EMPTY << (16 * (lane % 2))
                    self.assertTrue(waiting(frag))
                    frag[lane // 2] = encode(frag[lane // 2])
                    self.assertFalse(waiting(frag))


if __name__ == "__main__":
    unittest.main()
