"""scripts/train_v6.py, unchanged, with its Policy spread over four smaller GPUs (as scripts/train_v5_split.py did for v5).

train_v6.py keeps vLLM's engine and the HF training model on one 96 GB GPU. On 20 to 24 GB cards this
launcher replaces only the Policy class with v5.1's SplitPolicy (vLLM with tensor parallel over the first --tp visible
GPUs, the training model over the other two) and runs train_v6.main() otherwise as it is. The
run's setup in run.json gains a "hardware" entry and hardware.json records the GPUs.

Nothing in the experiment changes: same prompts, rewards, sampling settings, data order and RNG use. What differs is
numerics (another GPU type, sharded matrix products, the layer split), so a run here is not bit-identical to the same
run on one large GPU, and a comparison between the two carries that difference.

Usage: CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/train_v6_split.py --tp 2 --layers-on-first 14 --ple-on-cpu \
           [train_v6.py args..., with --vllm-mem 0.90 --logp-tokens 512 as in v5.1]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import scripts.train_v5_split as S  # noqa: E402
import scripts.train_v6 as T6  # noqa: E402


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--tp", type=int, default=2, help="vLLM tensor parallel size, on the first tp visible GPUs")
    ap.add_argument("--layers-on-first", type=int, default=14, help="decoder layers on the first training GPU")
    ap.add_argument("--ple-on-cpu", action="store_true", help="per-layer embedding table in CPU memory")
    own, rest = ap.parse_known_args()
    S.SPLIT.update({"tp": own.tp, "layers_on_first": own.layers_on_first, "ple_on_cpu": own.ple_on_cpu})
    out = rest[rest.index("--out") + 1] if "--out" in rest else None
    ov = Path(out) / "split_override.json" if out else None
    if ov and ov.exists():  # a placement change for a run in progress, read at every start (as in v5.1)
        o = json.loads(ov.read_text())
        S.SPLIT.update({k: o[k] for k in ("layers_on_first", "ple_on_cpu") if k in o})
        print(f"split override from {ov}: {o}", flush=True)
    T6.Policy = S.SplitPolicy
    T6.TranscriptLog = S.HardwareLog
    sys.argv = [sys.argv[0]] + rest
    T6.main()


if __name__ == "__main__":
    main()
