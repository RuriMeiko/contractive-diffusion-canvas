"""End-to-end correctness of the agent (tools on): exact maths answers, factual keywords, chat sanity.

  python -m agent.eval_agent --model Qwen/Qwen3-0.6B [--hook ckpt/x/steer_vector.pt] --out results.json
"""
import argparse, json, random, re, time
import torch
from agent.llm import Shell

FACTS = [("Thủ đô của Úc là gì?", ["canberra"]), ("Who won the 2022 FIFA World Cup?", ["argentin"]),
         ("Ai là tác giả Truyện Kiều?", ["nguyễn du"]), ("How tall is Mount Fuji in meters?", ["3776", "3,776", "3.776"]),
         ("Who is the CEO of Nvidia?", ["jensen"]), ("Sông dài nhất thế giới là sông nào?", ["nile", "nin", "amazon"]),
         ("What is the boiling point of ethanol in Celsius?", ["78"]), ("Ngày Quốc khánh Việt Nam là ngày nào?", ["2/9", "2 tháng 9", "september 2", "02/09"]),
         ("Which company makes the GeForce RTX 3060?", ["nvidia"]), ("Ai phát minh ra điện thoại?", ["bell"]),
         ("What is the chemical symbol of gold?", ["au"]), ("Thủ đô của Nhật Bản là gì?", ["tokyo", "tōkyō"]),
         ("In which year did World War II end?", ["1945"]), ("Hồ Hoàn Kiếm nằm ở thành phố nào?", ["hà nội", "hanoi"]),
         ("Who wrote 'Pride and Prejudice'?", ["austen"]), ("What is the largest planet in the solar system?", ["jupiter", "mộc"])]


def maths(seed, n):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        a, b, m = rng.randint(10**5, 10**9), rng.randint(10**5, 10**9), rng.choice([7, 11, 13, 97, 1000])
        if i % 2:
            out.append((f"Tính chính xác ({a} * {b}) mod {m}.", str((a * b) % m)))
        else:
            out.append((f"What is {a} + {b} * {m}? Exact number please.", str(a + b * m)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--hook", default=None, help="steer_vector.pt to subtract at runtime (always on)")
    ap.add_argument("--steer-think", default=None, help="steer_vector.pt applied only during thinking")
    ap.add_argument("--think", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    s = Shell(a.model)
    if a.hook:
        sv = torch.load(a.hook)
        v = sv["vector"].to(s.device, torch.bfloat16)
        def hook(m, i, o):
            return (o[0] - v,) + tuple(o[1:]) if isinstance(o, tuple) else o - v
        s.model.model.layers[sv["layer"]].register_forward_hook(hook)
    if a.steer_think:
        s.load_steer(a.steer_think)
    rows = []
    for kind, items in (("math", maths(7, 20)), ("fact", FACTS), ("chat", [("Chào bạn, bạn có thể giúp gì?", None), ("Kể một câu chuyện cười ngắn.", None)])):
        for q, gold in items:
            t = time.time()
            r = s.respond([{"role": "user", "content": q}], think=bool(a.think))
            ans = r["answer"]
            if kind == "math":
                ok = gold in re.sub(r"(?<=\d)[,\s.](?=\d)", "", ans)
            elif kind == "fact":
                ok = any(g in ans.lower() for g in gold)
            else:
                ok = len(ans.strip()) > 5 and "<tool_call>" not in ans
            rows.append({"kind": kind, "q": q, "ok": ok, "tools": [x["tool"] for x in r["trace"]], "sec": time.time() - t, "answer": ans[:300]})
            print(f"[{kind}] ok={ok} tools={rows[-1]['tools']} {time.time()-t:.1f}s | {ans[:100]!r}", flush=True)
    summ = {k: {"acc": sum(r["ok"] for r in rows if r["kind"] == k) / sum(r["kind"] == k for r in rows),
                "tool_rate": sum(bool(r["tools"]) for r in rows if r["kind"] == k) / sum(r["kind"] == k for r in rows),
                "sec": sum(r["sec"] for r in rows if r["kind"] == k) / sum(r["kind"] == k for r in rows)} for k in ("math", "fact", "chat")}
    print(json.dumps(summ, indent=1), flush=True)
    json.dump({"summary": summ, "rows": rows, "model": a.model, "hook": a.hook}, open(a.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
