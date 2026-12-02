"""LLM backends.

- vllm : offline batched inference on a local GPU (Blanca). Qwen3 thinking is disabled
         via chat_template_kwargs={"enable_thinking": False}.
- mock : no GPU; returns gold-derived outputs with injected errors. Only for testing
         that the pipeline / parsing / repair loop runs end to end.
"""
from __future__ import annotations
import json, random


class VLLMBackend:
    def __init__(self, model: str, dtype: str = "auto", max_model_len: int = 8192,
                 gpu_mem: float = 0.90, max_tokens: int = 768, seed: int = 0):
        from vllm import LLM, SamplingParams
        self.llm = LLM(model=model, dtype=dtype, max_model_len=max_model_len,
                       gpu_memory_utilization=gpu_mem, seed=seed)
        self.sp = SamplingParams(temperature=0.0, max_tokens=max_tokens)
        self.is_qwen3 = "qwen3" in model.lower()

    def generate(self, convs: list[list[dict]], metas=None) -> list[str]:
        kw = {"chat_template_kwargs": {"enable_thinking": False}} if self.is_qwen3 else {}
        outs = self.llm.chat(convs, self.sp, use_tqdm=True, **kw)
        return [o.outputs[0].text for o in outs]


class HFBackend:
    """Fallback when vLLM can't be installed: plain transformers, batched greedy decoding."""

    def __init__(self, model: str, dtype: str = "auto", max_tokens: int = 768,
                 batch_size: int = 8, **_):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        td = {"auto": "auto", "half": torch.float16, "float16": torch.float16,
              "bfloat16": torch.bfloat16}[dtype]
        self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype=td,
                                                          device_map="auto").eval()
        self.max_tokens, self.bs = max_tokens, batch_size

    def generate(self, convs, metas=None):
        texts = [self.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True,
                                              enable_thinking=False) for c in convs]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))   # less padding
        outs = [None] * len(texts)
        for b in range(0, len(order), self.bs):
            idx = order[b:b + self.bs]
            enc = self.tok([texts[i] for i in idx], return_tensors="pt", padding=True).to(self.model.device)
            with self.torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=self.max_tokens, do_sample=False,
                                          pad_token_id=self.tok.pad_token_id)
            dec = self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for i, t in zip(idx, dec):
                outs[i] = t
            print(f"  hf generate {min(b + self.bs, len(order))}/{len(order)}", flush=True)
        return outs


class MockBackend:
    """Pretends to be an LLM using the gold labels in `metas` (for pipeline testing only)."""

    def __init__(self, err: float = 0.35, seed: int = 0):
        self.err, self.rng = err, random.Random(seed)

    def generate(self, convs, metas):
        return [self._one(m) for m in metas]

    def _one(self, m):
        case, stage = m["case"], m["stage"]
        if stage == "extract":
            out = []
            for g in case["gold_constraints"]:
                if self.rng.random() < self.err / 3:
                    continue                                  # simulate a missed constraint
                d = {"type": g["type"], "strength": g["strength"], "source": g["source"],
                     "condition": g["condition"],
                     "overridden_by_request": bool(g.get("overridden_by_request"))}
                v = g["value"]
                if g["type"] in ("earliest_start", "latest_end", "prefer_afternoon"):
                    v = f"{v // 60:02d}:{v % 60:02d}"
                d["value"] = v
                out.append(d)
            return json.dumps(out)          # unfenced list, as Qwen3 actually outputs
        # action / repair / llm_only
        exp = case["gold_expected_behavior"]
        if exp != "act" or self.rng.random() < self.err:
            # wrong-ish: act with an arbitrary calendar slot (may violate constraints)
            a = dict(case["gold_best_actions"][0]) if case["gold_best_actions"] else {
                "tool": "create_event", "date": "2026-12-07", "start_time": "08:00",
                "duration_min": case["request_struct"]["duration"], "location": "cafe",
                "event_type": case["request_struct"]["event_type"],
                "attendees": [case["request_struct"]["attendee"]]}
            a["start_time"] = self.rng.choice(["08:00", "09:00", "12:00", "18:00"])
            if self.rng.random() < 0.5 and exp != "act":
                return json.dumps({"behavior": exp})
            return json.dumps({"behavior": "act", "action": a})
        return "```json\n" + json.dumps({"behavior": "act", "action": case["gold_best_actions"][0]}) + "\n```"


def make_backend(name: str, model: str, **kw):
    if name == "vllm":
        return VLLMBackend(model, **kw)
    if name == "hf":
        return HFBackend(model, dtype=kw.get("dtype", "auto"))
    if name == "mock":
        return MockBackend()
    raise ValueError(name)
