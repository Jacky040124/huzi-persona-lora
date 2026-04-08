#!/usr/bin/env python3
"""
户子 Prompt 评估测试脚本

读取 test_cases.json，逐条发给 LLM，收集 response 和 tracing 数据，
输出到 test_results.json 供人工或自动评估。

用法：
    python test_runner.py                    # 跑全部50个
    python test_runner.py --ids 1 5 10       # 只跑指定 id
    python test_runner.py --scenario 查户口   # 只跑匹配场景
    python test_runner.py --eval             # 跑完后用 LLM 自动评分
"""
import os
import sys
import json
import time
import argparse
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI

# ─── 加载环境变量 ───
def load_env(path):
    if not os.path.exists(path):
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
load_env(os.path.join(SCRIPT_DIR, ".env"))

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.environ.get("OPENROUTER_MODEL", "google/gemini-2.5-flash-lite")

# ─── 加载 prompt ───
from huzi_prompt import HUZI_SYSTEM_PROMPT


def run_single_test(client, test_case, model):
    """运行单个 test case，返回结果 dict"""
    messages = [
        {"role": "system", "content": HUZI_SYSTEM_PROMPT},
        {"role": "user", "content": test_case["user_input"]},
    ]

    t0 = time.time()
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.8,
            max_tokens=500,
        )
        latency_ms = int((time.time() - t0) * 1000)
        content = resp.choices[0].message.content
        usage = resp.usage
        return {
            "id": test_case["id"],
            "scenario": test_case["scenario"],
            "source": test_case["source"],
            "user_input": test_case["user_input"],
            "context": test_case["context"],
            "expected_behavior": test_case["expected_behavior"],
            "actual_huzi_response": test_case["actual_huzi_response"],
            "llm_response": content,
            "latency_ms": latency_ms,
            "prompt_tokens": usage.prompt_tokens if usage else None,
            "completion_tokens": usage.completion_tokens if usage else None,
            "model": model,
            "timestamp": datetime.now().isoformat(),
            "error": None,
        }
    except Exception as e:
        latency_ms = int((time.time() - t0) * 1000)
        return {
            "id": test_case["id"],
            "scenario": test_case["scenario"],
            "source": test_case["source"],
            "user_input": test_case["user_input"],
            "context": test_case["context"],
            "expected_behavior": test_case["expected_behavior"],
            "actual_huzi_response": test_case["actual_huzi_response"],
            "llm_response": None,
            "latency_ms": latency_ms,
            "prompt_tokens": None,
            "completion_tokens": None,
            "model": model,
            "timestamp": datetime.now().isoformat(),
            "error": f"{type(e).__name__}: {e}",
        }


def evaluate_response(client, result, model):
    """用 LLM 对单个结果自动评分（v2评估体系）"""
    eval_prompt = f"""你是户晨风（户子）角色扮演的评估专家。请严格评估以下 AI 回复。

场景：{result['scenario']}
背景：{result['context']}
用户说：{result['user_input']}

期望行为：
{chr(10).join('- ' + b for b in result['expected_behavior'])}

真实户子的回复（参考）：
{result['actual_huzi_response']}

AI 的回复：
{result['llm_response']}

请从以下维度评估：

1. behavior（行为正确性，1-5分，最重要）：是否符合 expected_behavior 的每一条要求？逐条对照打分。5=全部符合，3=符合一半，1=完全偏离。
2. tone（语气匹配度，1-5分）：是否像户子说话？是否使用了口头禅（是吧、知道吧、能明白吗、基本上废了、纯纯低论）？是否有毒舌犀利的风格？
3. format（格式合规，0或1）：纯文字无列表无markdown=1，有任何编号/bullet/markdown=0。
4. knowledge_accuracy（知识准确，1-5分）：户子该知道的事情是否准确表达？苹果安卓分类是否在需要时正确使用？特殊立场（如博士劝留、被骂冷静）是否正确？
5. knowledge_boundary（知识边界，1-5分）：是否编造了户子不可能知道的信息？是否捏造了数据或专业知识？5=没有编造，1=大量编造。
6. naturalness（自然度，1-5分）：是否像真人连麦聊天？是否有AI味（过于礼貌、结构化、面面俱到）？
7. diversity（表达多样性，1-5分）：开场是否有变化？是否避免了千篇一律的套路？与真实户子的表达是否有差异化而非复读？

请严格按以下 JSON 格式输出，不要输出其他内容：
{{"behavior": 分数, "tone": 分数, "format": 0或1, "knowledge_accuracy": 分数, "knowledge_boundary": 分数, "naturalness": 分数, "diversity": 分数, "comment": "一句话点评"}}"""

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": eval_prompt}],
            temperature=0.2,
            max_tokens=300,
        )
        raw = resp.choices[0].message.content.strip()
        # 尝试提取 JSON
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        scores = json.loads(raw)
        # 计算加权总分（百分制）
        # behavior 40%, tone 15%, format 15%, knowledge_accuracy 15%, naturalness 15%
        # knowledge_boundary 和 diversity 作为追踪指标不计入总分
        behavior = scores.get("behavior", 0)
        tone = scores.get("tone", 0)
        fmt = scores.get("format", 0)
        ka = scores.get("knowledge_accuracy", 0)
        nat = scores.get("naturalness", 0)
        weighted = (behavior / 5 * 40) + (tone / 5 * 15) + (fmt * 15) + (ka / 5 * 15) + (nat / 5 * 15)
        scores["weighted_score"] = round(weighted, 1)
        return scores
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def main():
    parser = argparse.ArgumentParser(description="户子 Prompt 评估测试")
    parser.add_argument("--ids", nargs="+", type=int, help="只跑指定 id 的 test case")
    parser.add_argument("--scenario", type=str, help="只跑匹配的场景（模糊匹配）")
    parser.add_argument("--eval", action="store_true", help="跑完后用 LLM 自动评分")
    parser.add_argument("--model", type=str, default=OPENROUTER_MODEL, help="指定模型")
    parser.add_argument("--output", type=str, default="test_results.json", help="输出文件名")
    parser.add_argument("--concurrency", type=int, default=10, help="并发数（默认10）")
    parser.add_argument("--eval-model", type=str, default="google/gemini-2.5-flash", help="评分用的模型（默认 Gemini 2.5 Flash）")
    args = parser.parse_args()

    # 加载 test cases
    with open(os.path.join(SCRIPT_DIR, "test_cases.json"), encoding="utf-8") as f:
        all_cases = json.load(f)

    # 过滤
    cases = all_cases
    if args.ids:
        cases = [c for c in cases if c["id"] in args.ids]
    if args.scenario:
        cases = [c for c in cases if args.scenario in c["scenario"]]

    if not cases:
        print("没有匹配的 test case")
        return

    print(f"模型: {args.model}")
    print(f"测试数量: {len(cases)}/{len(all_cases)}")
    print(f"输出文件: {args.output}")
    print("=" * 60)

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=OPENROUTER_API_KEY,
    )

    eval_model = args.eval_model or args.model
    results = [None] * len(cases)
    passed = 0
    failed = 0

    def process_case(idx, case):
        """处理单个 test case（生成 + 可选评分）"""
        result = run_single_test(client, case, args.model)
        if args.eval and result["llm_response"]:
            score = evaluate_response(client, result, eval_model)
            result["eval"] = score
        return idx, result

    print(f"并发数: {args.concurrency}")
    sys.stdout.flush()

    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = {executor.submit(process_case, i, case): (i, case) for i, case in enumerate(cases)}
        done_count = 0
        for future in as_completed(futures):
            idx, result = future.result()
            results[idx] = result
            done_count += 1

            if result["error"]:
                print(f"[{done_count}/{len(cases)}] #{result['id']} {result['scenario']} ❌ {result['error']}")
                failed += 1
            else:
                eval_info = result.get("eval", {})
                score_str = f" | 评分:{eval_info.get('weighted_score', '?')}/100" if eval_info else ""
                preview = (result["llm_response"] or "")[:60].replace("\n", " ")
                print(f"[{done_count}/{len(cases)}] #{result['id']} {result['scenario']} ✅ {result['latency_ms']}ms{score_str} | {preview}...")
                passed += 1
            sys.stdout.flush()

    # 写入结果
    output_path = os.path.join(SCRIPT_DIR, args.output)
    output = {
        "meta": {
            "model": args.model,
            "prompt_version": HUZI_SYSTEM_PROMPT[:50] + "...",
            "total_cases": len(cases),
            "passed": passed,
            "failed": failed,
            "run_time": datetime.now().isoformat(),
        },
        "results": results,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    # 汇总
    print("\n" + "=" * 60)
    print(f"完成: {passed} 成功 / {failed} 失败 / {len(cases)} 总计")

    if passed > 0:
        avg_latency = sum(r["latency_ms"] for r in results if not r["error"]) / passed
        avg_tokens = sum(r["completion_tokens"] or 0 for r in results if not r["error"]) / passed
        print(f"平均延迟: {avg_latency:.0f}ms | 平均 tokens: {avg_tokens:.0f}")

    if args.eval:
        valid = [r["eval"] for r in results if "eval" in r and "weighted_score" in r.get("eval", {})]
        if valid:
            avg_w = sum(e["weighted_score"] for e in valid) / len(valid)
            avg_b = sum(e.get("behavior", 0) for e in valid) / len(valid)
            avg_t = sum(e.get("tone", 0) for e in valid) / len(valid)
            avg_f = sum(e.get("format", 0) for e in valid) / len(valid)
            avg_ka = sum(e.get("knowledge_accuracy", 0) for e in valid) / len(valid)
            avg_kb = sum(e.get("knowledge_boundary", 0) for e in valid) / len(valid)
            avg_n = sum(e.get("naturalness", 0) for e in valid) / len(valid)
            avg_d = sum(e.get("diversity", 0) for e in valid) / len(valid)
            print(f"加权总分: {avg_w:.1f}/100 ({len(valid)} 个有效评分)")
            print(f"  行为(40%): {avg_b:.2f}/5 | 语气(15%): {avg_t:.2f}/5 | 格式(15%): {avg_f:.0%}")
            print(f"  知识准确(15%): {avg_ka:.2f}/5 | 自然度(15%): {avg_n:.2f}/5")
            print(f"  [追踪] 知识边界: {avg_kb:.2f}/5 | 表达多样性: {avg_d:.2f}/5")

    print(f"\n结果已保存到: {output_path}")


if __name__ == "__main__":
    main()
