"""Add ``--quant {int8,fp8}`` to a copy of the --client-tools moshi server.

The production server (personaplex-integration/personaplex-finetuning, branch personaplex) has
--client-tools but no --quant; the main personaplex-finetuning checkout has --quant
(moshi/utils/quant.py, see quantization_report.md) but no --client-tools. build_server.sh copies
the former and overlays quant.py / gating.py / transformer.py from the latter (their only
differences are the quant hooks); this script ports the four server.py edits, exactly as they are
in the main checkout. Every anchor must match once, or it fails without writing.

    python add_quant.py <server.py>
"""
import sys

EDITS = [
    # (anchor, replacement)
    ("from .utils.tool_exec import AGENT_TOOLS, ActionToolRunner, declared_tool_names\n",
     "from .utils.tool_exec import AGENT_TOOLS, ActionToolRunner, declared_tool_names\n"
     "from .utils.quant import QUANT_DTYPES, check_quant_support, quantize_lm\n"),
    ('''    parser.add_argument("--cpu-offload", action="store_true",
                        help="Offload LM model layers to CPU when GPU memory is insufficient. "
                             "Requires 'accelerate' package.")
''',
     '''    parser.add_argument("--cpu-offload", action="store_true",
                        help="Offload LM model layers to CPU when GPU memory is insufficient. "
                             "Requires 'accelerate' package.")
    parser.add_argument("--quant", choices=sorted(QUANT_DTYPES), default=None,
                        help="Store the LM's linear weights in 8 bits (per-channel scale), applied "
                             "after any adapter merge. Halves LM VRAM (~17 GB -> ~9 GB).")
'''),
    ("    args = parser.parse_args()\n\n",
     "    args = parser.parse_args()\n"
     "    if args.quant:\n"
     "        # Before the ~minutes-long model load, so an unsupported mode fails immediately.\n"
     "        check_quant_support(args.quant, args.device)\n\n"),
    ("        lm = loaders.get_moshi_lm(args.moshi_weight, device=args.device,\n",
     "        # With --quant, build and merge on CPU so the bf16 copy never has to fit on the GPU.\n"
     "        lm = loaders.get_moshi_lm(args.moshi_weight, device=\"cpu\" if args.quant else args.device,\n"),
    ("        del adapter_ckpt\n\n    lm.eval()\n",
     "        del adapter_ckpt\n\n    if args.quant:\n        quantize_lm(lm, args.quant, args.device)\n    lm.eval()\n"),
]


def main(path: str) -> None:
    src = open(path).read()
    if "check_quant_support" in src:
        print(f"[add_quant] {path} already has --quant")
        return
    for anchor, repl in EDITS:
        n = src.count(anchor)
        if n != 1:
            sys.exit(f"[add_quant] anchor found {n} times (expected 1), nothing written:\n{anchor}")
        src = src.replace(anchor, repl)
    open(path, "w").write(src)
    print(f"[add_quant] {path}: --quant added")


if __name__ == "__main__":
    main(sys.argv[1])
