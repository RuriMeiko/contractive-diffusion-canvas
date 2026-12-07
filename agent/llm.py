"""Qwen3 shell with strictly valid tool calls.

Free generation until the model emits <tool_call> (or <|im_end|>). Inside a tool call, decoding is
constrained: the tool name can only be one of the registered tools and the arguments must match
that tool's JSON schema (lm-format-enforcer), then </tool_call> is appended. So every tool call the
agent executes parses and validates by construction.
"""
from __future__ import annotations

import json
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

from agent import tools as T

SYSTEM = (
    "Bạn là trợ lý suy luận chính xác. Trả lời bằng ngôn ngữ của người dùng, ngắn gọn.\n"
    "- Với sự kiện, số liệu, tin mới hoặc điều bạn không chắc: gọi web_search (rồi fetch_page nếu cần) và "
    "trích nguồn bằng URL. Không bịa thông tin.\n"
    "- Với phép tính, đại số: gọi python và dùng kết quả của nó.\n"
    "- Nếu dữ kiện thiếu hoặc mâu thuẫn, nói rõ chỗ thiếu thay vì đoán."
)


class StopOn(StoppingCriteria):
    def __init__(self, ids):
        self.ids = set(ids)

    def __call__(self, input_ids, scores, **kw):
        return int(input_ids[0, -1]) in self.ids


class Shell:
    def __init__(self, model_name="Qwen/Qwen3-0.6B", device="cuda", adapter=None):
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16).to(device).eval()
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter).eval()
        self.device = device
        self.tc_open = self.tok.convert_tokens_to_ids("<tool_call>")
        self.tc_close = self.tok.convert_tokens_to_ids("</tool_call>")
        self.im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.think_end = self.tok.convert_tokens_to_ids("</think>")
        self._parsers = {}
        self.steer_on = False   # phase-conditional steering: only while the model is thinking

    def load_steer(self, path):
        sv = torch.load(path)
        v = sv["vector"].to(self.device, torch.bfloat16)

        def hook(m, i, o):
            if not self.steer_on:
                return o
            return (o[0] - v,) + tuple(o[1:]) if isinstance(o, tuple) else o - v
        self.model.model.layers[sv["layer"]].register_forward_hook(hook)

    # ---- constrained pieces (no external grammar library: valid JSON by construction)
    def _logprob(self, ids, cont):
        """sum log p(cont | ids) under the model (teacher forcing)."""
        c = self._enc(cont)
        x = torch.cat([ids, c], 1)
        lp = torch.log_softmax(self.model(x).logits[0, ids.shape[1] - 1:-1].float(), -1)
        return float(lp.gather(1, c[0][:, None]).sum())

    def _gen_string(self, ids, max_new):
        """Free generation of a JSON string body; stops at the first unescaped quote."""
        out = ids
        body = ""
        for _ in range(max_new):
            nxt = self.model.generate(out, max_new_tokens=8, do_sample=False, pad_token_id=self.tok.eos_token_id,
                                      eos_token_id=self.im_end)
            new = nxt[0, out.shape[1]:]
            body += self.tok.decode(new, skip_special_tokens=True)
            out = nxt
            esc, end = False, None
            for i, ch in enumerate(body):
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    end = i
                    break
            if end is not None or len(new) == 0 or int(new[-1]) == self.im_end:
                body = body[:end] if end is not None else body
                break
        try:
            return json.loads('"' + body + '"')
        except json.JSONDecodeError:
            return body

    def _gen_int(self, ids):
        out = self.model.generate(ids, max_new_tokens=4, do_sample=False, pad_token_id=self.tok.eos_token_id)
        m = re.match(r"\s*(-?\d+)", self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
        return int(m.group(1)) if m else None

    def _tool_call(self, ids):
        """ids end with <tool_call>. Returns (text, name, args) with a schema-valid args dict."""
        head = '\n{"name": "'
        ids2 = torch.cat([ids, self._enc(head)], 1)
        scores = {n: self._logprob(ids2, n + '"') for n in T.TOOLS}
        name = max(scores, key=scores.get)
        schema = T.TOOLS[name]["parameters"]
        args, prefix = {}, head + name + '", "arguments": {'
        for i, key in enumerate(schema["required"]):
            prefix += ("" if i == 0 else ", ") + json.dumps(key) + ": "
            typ = schema["properties"][key]["type"]
            if typ == "string":
                val = self._gen_string(torch.cat([ids, self._enc(prefix + '"')], 1), 160 if name == "python" else 32)
            else:
                val = self._gen_int(torch.cat([ids, self._enc(prefix)], 1))
            args[key] = val
            prefix += json.dumps(val, ensure_ascii=False)
        return prefix + "}}\n", name, args

    def _enc(self, s):
        return torch.tensor([self.tok.encode(s, add_special_tokens=False)], device=self.device)

    # ---- one assistant turn (may contain several tool calls)
    @torch.no_grad()
    def respond(self, messages, think=False, max_rounds=6, max_new=768, on_event=None, think_budget=512):
        msgs = [{"role": "system", "content": SYSTEM}] + list(messages)
        trace = []
        for _ in range(max_rounds):
            prompt = self.tok.apply_chat_template(msgs, tools=T.openai_tools(), add_generation_prompt=True,
                                                  tokenize=False, enable_thinking=think)
            ids = self._enc(prompt)
            if think:  # bounded thinking: close </think> ourselves if the budget runs out
                self.steer_on = True
                out = self.model.generate(ids, max_new_tokens=think_budget, do_sample=False, pad_token_id=self.tok.eos_token_id,
                                          stopping_criteria=StoppingCriteriaList([StopOn([self.think_end, self.tc_open, self.im_end])]))
                self.steer_on = False
                last = int(out[0, -1])
                if last == self.im_end and self.think_end not in out[0, ids.shape[1]:].tolist():
                    # the model "answered" inside an unclosed think block and stopped: drop <|im_end|>,
                    # close the block ourselves and make it write the visible answer
                    out, last = out[:, :-1], -1
                if last not in (self.think_end, self.tc_open, self.im_end):
                    out = torch.cat([out, self._enc("\n</think>\n\n")], 1)
                if last not in (self.tc_open, self.im_end):
                    out = self.model.generate(out, max_new_tokens=max_new, do_sample=False, pad_token_id=self.tok.eos_token_id,
                                              stopping_criteria=StoppingCriteriaList([StopOn([self.tc_open, self.im_end])]))
            else:
                out = self.model.generate(ids, max_new_tokens=max_new, do_sample=False, pad_token_id=self.tok.eos_token_id,
                                          stopping_criteria=StoppingCriteriaList([StopOn([self.tc_open, self.im_end])]))
            new = out[0, ids.shape[1]:]
            text = self.tok.decode(new, skip_special_tokens=False)
            if len(new) and int(new[-1]) == self.tc_open:
                pre = self.tok.decode(new[:-1], skip_special_tokens=True)
                call_txt, name, args = self._tool_call(out)
                result = T.call(name, args)
                trace.append({"tool": name, "args": args, "result": json.loads(result)})
                if on_event:
                    on_event({"tool": name, "args": args})
                msgs.append({"role": "assistant", "content": pre,
                             "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}]})
                msgs.append({"role": "tool", "content": result})
                continue
            answer = self.tok.decode(new, skip_special_tokens=True)
            answer = re.sub(r"<think>.*?(</think>|$)", "", answer, flags=re.S).strip()
            return {"answer": answer, "trace": trace}
        return {"answer": "(dừng: quá số vòng gọi tool)", "trace": trace}
