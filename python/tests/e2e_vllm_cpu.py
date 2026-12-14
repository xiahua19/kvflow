"""Real vLLM CPU end-to-end check for the kvflow connector.

Needs torch, vLLM and a local ``facebook/opt-125m`` checkpoint. Not part of
``make python-tests``; run through ``make vllm-e2e``, which runs the same prompt
stream twice (once with the connector, once without) and compares the tokens.

The prompt stream shares a 384-token prefix (three 128-token pages), so the
second and third requests must restore pages from kvflow instead of prefilling
them. Restored bytes are compared indirectly: if they were wrong, greedy
decoding would diverge from the baseline.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "python"))

MODEL = os.environ.get("KVFLOW_VLLM_MODEL", "facebook/opt-125m")
PORT_FILE = os.environ.get("KVFLOW_VLLM_PORT_FILE", "/tmp/kvflow-vllm-e2e.port")


def _metrics():
    with open(PORT_FILE) as f:
        port = int(f.read().strip())
    with urllib.request.urlopen("http://127.0.0.1:%d/api/metrics" % port, timeout=5) as r:
        return json.load(r)["counters"]


def run(baseline: bool) -> dict:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig

    kwargs = {}
    if not baseline:
        kwargs["kv_transfer_config"] = KVTransferConfig(
            kv_connector="KvflowConnector", kv_role="kv_both",
            kv_connector_module_path="kvflow.vllm_connector",
            kv_connector_extra_config={"kvflow_host_bytes": 512 << 20,
                                       "kvflow_port_file": PORT_FILE})
    llm = LLM(model=MODEL, dtype="float32", max_model_len=640,
              gpu_memory_utilization=0.3, enforce_eager=True,
              enable_prefix_caching=False, **kwargs)
    tokenizer = llm.get_tokenizer()
    prefix = tokenizer.encode("The quick brown fox jumps over the lazy dog. " * 40)[:384]
    assert len(prefix) == 384
    suffixes = (" Once upon a time", " Meanwhile the cat", " In the end we")
    prompts = [{"prompt_token_ids": prefix + tokenizer.encode(s)} for s in suffixes]
    outputs = []
    for i, prompt in enumerate(prompts):
        out = llm.generate([prompt], SamplingParams(temperature=0, max_tokens=8))
        tokens = out[0].outputs[0].token_ids
        outputs.append(list(tokens))
        counters = None if baseline else _metrics()
        print("request %d: %s %s" % (i, tokens, counters or ""), flush=True)
    return {"outputs": outputs, "metrics": None if baseline else _metrics()}


def compare(a_path: str, b_path: str) -> None:
    with open(a_path) as f:
        a = json.load(f)
    with open(b_path) as f:
        b = json.load(f)
    assert a["outputs"] == b["outputs"], "generated tokens diverged: %r != %r" % (
        a["outputs"], b["outputs"])
    m = a["metrics"]
    assert m is not None and m["load_pages"] >= 6, (
        "expected at least two 3-page restores, got %r" % m)
    assert m["store_pages"] >= 3 and m["matched_tokens"] >= 768, m
    print("OK: %d requests, identical tokens, load_pages=%d store_pages=%d "
          "matched_tokens=%d" % (len(a["outputs"]), m["load_pages"],
                                 m["store_pages"], m["matched_tokens"]))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", action="store_true")
    p.add_argument("--out")
    p.add_argument("--compare", nargs=2, metavar=("KVFLOW_JSON", "BASELINE_JSON"))
    args = p.parse_args()
    if args.compare:
        compare(*args.compare)
        return
    result = run(args.baseline)
    if result["metrics"] is not None:
        assert result["metrics"]["load_pages"] >= 6, result["metrics"]
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(result, f)


if __name__ == "__main__":
    main()
