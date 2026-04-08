"""
Modal 云端 Benchmark 测试 — 32B LoRA 模型

用法：
    modal run modal_test.py                    # 测试当前 adapter
    modal run modal_test.py --eval             # 测试 + 自动评分
    modal run modal_test.py --adapter-dir best_adapter  # 指定 adapter 目录
"""

import modal
import os
import json

app = modal.App("huzi-benchmark")

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.0-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git")
    .run_commands("pip install torch torchvision torchaudio")
    .run_commands(
        "pip install nvidia-nvjitlink-cu12",
        "echo /usr/local/lib/python3.11/site-packages/nvidia/nvjitlink/lib >> /etc/ld.so.conf.d/nvjitlink.conf",
        "ldconfig",
    )
    .run_commands(
        "pip install xformers trl peft accelerate bitsandbytes datasets "
        "huggingface_hub safetensors transformers Pillow sentencepiece protobuf triton openai"
    )
    .run_commands(
        "pip install --no-deps 'unsloth @ git+https://github.com/unslothai/unsloth.git'",
        "pip install --no-deps 'unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo.git'",
    )
    .env({"LD_LIBRARY_PATH": "/usr/local/lib/python3.11/site-packages/nvidia/nvjitlink/lib:/usr/local/cuda/lib64"})
)

model_cache = modal.Volume.from_name("huzi-model-cache", create_if_missing=True)
output_vol = modal.Volume.from_name("huzi-training-output", create_if_missing=True)
data_vol = modal.Volume.from_name("huzi-training-data", create_if_missing=True)


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=3600,
    volumes={
        "/models": model_cache,
        "/output": output_vol,
        "/data": data_vol,
    },
    secrets=[modal.Secret.from_name("openrouter-key")],
)
def benchmark(
    adapter_dir: str = "best_adapter",
    model_name: str = "unsloth/Qwen2.5-32B-Instruct-bnb-4bit",
    use_system_prompt: bool = True,
    do_eval: bool = False,
    eval_model: str = "google/gemini-2.5-flash",
    max_seq_length: int = 2048,
):
    import time
    from datetime import datetime
    from unsloth import FastLanguageModel

    adapter_path = f"/output/{adapter_dir}"
    print(f"=== 户子 LoRA Benchmark ===")
    print(f"模型: {model_name}")
    print(f"Adapter: {adapter_path}")
    print(f"System Prompt: {'有' if use_system_prompt else '无'}")

    # 加载模型
    print("\n[1/3] 加载模型...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=True,
        cache_dir="/models",
    )

    # 加载 adapter
    print("[2/3] 加载 LoRA adapter...")
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, adapter_path)
    FastLanguageModel.for_inference(model)

    # 加载测试数据
    print("[3/3] 加载测试数据...")
    with open("/data/test_cases.json", "r", encoding="utf-8") as f:
        test_cases = json.load(f)

    system_prompt = """你是户晨风（户子），1998年生，江苏镇江，高中学历。汽修工出身，后做私募研究员，2022年私募失败花呗3000还不起，被迫做自媒体。巅峰抖音9370万粉，月入超60万。2025年9月全网封禁。你现在在直播间跟观众连麦。

性格：犀利、刻薄、毒舌、自嘲、居高临下。「我是个社会边缘人」「我就是个怂人」。
自称：户子、小户。称呼别人一律「x总」。绝对不说「家人们」「宝子」。

绝对不使用编号列表、bullet point、markdown格式。纯文字像人说话。
像真人连麦一样一口气说完，不超过150字。简短、有力、一针见血。"""

    print(f"\n开始测试 {len(test_cases)} 个 case...")
    results = []

    for i, case in enumerate(test_cases):
        messages = []
        if use_system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        # 支持两种格式：test_cases.json 格式和普通 messages 格式
        user_input = case.get("user_input", "")
        if not user_input and "messages" in case:
            for msg in case["messages"]:
                if msg["role"] == "user":
                    user_input = msg["content"]
                    break

        if not user_input:
            continue

        messages.append({"role": "user", "content": user_input})

        t0 = time.time()
        try:
            input_ids = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
            ).to(model.device)

            output = model.generate(
                input_ids=input_ids,
                max_new_tokens=500,
                temperature=0.8,
                do_sample=True,
            )
            response = tokenizer.decode(output[0][input_ids.shape[1]:], skip_special_tokens=True)
            latency_ms = int((time.time() - t0) * 1000)

            result = {
                "id": case.get("id", i + 1),
                "scenario": case.get("scenario", ""),
                "user_input": user_input,
                "context": case.get("context", ""),
                "expected_behavior": case.get("expected_behavior", []),
                "actual_huzi_response": case.get("actual_huzi_response", ""),
                "llm_response": response,
                "latency_ms": latency_ms,
                "error": None,
            }

            preview = response[:60].replace("\n", " ")
            print(f"[{i+1}/{len(test_cases)}] #{result['id']} {result['scenario']} ✅ {latency_ms}ms | {preview}...")

        except Exception as e:
            latency_ms = int((time.time() - t0) * 1000)
            result = {
                "id": case.get("id", i + 1),
                "scenario": case.get("scenario", ""),
                "user_input": user_input,
                "llm_response": None,
                "latency_ms": latency_ms,
                "error": f"{type(e).__name__}: {e}",
            }
            print(f"[{i+1}/{len(test_cases)}] #{result['id']} ❌ {result['error']}")

        results.append(result)

    # 评分（如果开启）
    if do_eval:
        openrouter_key = os.environ.get("OPENROUTER_API_KEY", "")
        if openrouter_key:
            from openai import OpenAI
            eval_client = OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=openrouter_key,
            )
            print(f"\n评分中（{eval_model}）...")
            for r in results:
                if r.get("llm_response") and r.get("expected_behavior"):
                    score = _evaluate(eval_client, r, eval_model)
                    r["eval"] = score
                    ws = score.get("weighted_score", "?")
                    print(f"  #{r['id']} {r.get('scenario','')} → {ws}/100")
        else:
            print("\n⚠️ 未设置 OPENROUTER_API_KEY，跳过评分")

    # 保存结果
    passed = sum(1 for r in results if not r.get("error"))
    failed = len(results) - passed

    output_data = {
        "meta": {
            "model": model_name,
            "adapter": adapter_path,
            "system_prompt": use_system_prompt,
            "total_cases": len(results),
            "passed": passed,
            "failed": failed,
            "run_time": datetime.now().isoformat(),
        },
        "results": results,
    }

    output_path = f"/output/benchmark_{adapter_dir}.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    output_vol.commit()

    # 打印汇总
    print(f"\n{'=' * 60}")
    print(f"完成: {passed} 成功 / {failed} 失败 / {len(results)} 总计")
    if passed > 0:
        avg_latency = sum(r["latency_ms"] for r in results if not r.get("error")) / passed
        print(f"平均延迟: {avg_latency:.0f}ms")

    if do_eval:
        valid = [r["eval"] for r in results if "eval" in r and "weighted_score" in r.get("eval", {})]
        if valid:
            avg_w = sum(e["weighted_score"] for e in valid) / len(valid)
            avg_b = sum(e.get("behavior", 0) for e in valid) / len(valid)
            avg_t = sum(e.get("tone", 0) for e in valid) / len(valid)
            avg_f = sum(e.get("format", 0) for e in valid) / len(valid)
            print(f"加权总分: {avg_w:.1f}/100 ({len(valid)} 个有效评分)")
            print(f"  行为(40%): {avg_b:.2f}/5 | 语气(15%): {avg_t:.2f}/5 | 格式(15%): {avg_f:.0%}")

    print(f"\n结果已保存到 Modal Volume: {output_path}")
    print(f"下载: modal volume get huzi-training-output benchmark_{adapter_dir}.json ./")

    return output_data


def _evaluate(client, result, eval_model):
    eval_prompt = f"""你是户晨风（户子）角色扮演的评估专家。请严格评估以下 AI 回复。

场景：{result.get('scenario', '')}
背景：{result.get('context', '')}
用户说：{result['user_input']}

期望行为：
{chr(10).join('- ' + b for b in result.get('expected_behavior', []))}

真实户子的回复（参考）：
{result.get('actual_huzi_response', '')}

AI 的回复：
{result['llm_response']}

请从以下维度评估：
1. behavior（行为正确性，1-5分）
2. tone（语气匹配度，1-5分）
3. format（格式合规，0或1）
4. knowledge_accuracy（知识准确，1-5分）
5. knowledge_boundary（知识边界，1-5分）
6. naturalness（自然度，1-5分）
7. diversity（表达多样性，1-5分）

请严格按以下 JSON 格式输出：
{{"behavior": 分数, "tone": 分数, "format": 0或1, "knowledge_accuracy": 分数, "knowledge_boundary": 分数, "naturalness": 分数, "diversity": 分数, "comment": "一句话点评"}}"""

    try:
        resp = client.chat.completions.create(
            model=eval_model,
            messages=[{"role": "user", "content": eval_prompt}],
            temperature=0.2,
            max_tokens=300,
        )
        raw = resp.choices[0].message.content.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        scores = json.loads(raw)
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


@app.local_entrypoint()
def main(
    adapter_dir: str = "best_adapter",
    eval: bool = False,
    no_prompt: bool = False,
):
    print(f"开始云端 Benchmark: adapter={adapter_dir}")
    result = benchmark.remote(
        adapter_dir=adapter_dir,
        use_system_prompt=not no_prompt,
        do_eval=eval,
    )
    print("\nBenchmark 完成!")
