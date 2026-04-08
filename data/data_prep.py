#!/usr/bin/env python3
"""
户子 LoRA 微调 — 数据准备脚本

Phase 1: 从语料库提取、切分、筛选、格式化训练数据

用法：
    python3 data_prep.py --step parse        # Step 1: 解析转录，切分对话段落
    python3 data_prep.py --step filter        # Step 2: 质量筛选（用 LLM 打分）
    python3 data_prep.py --step format        # Step 3: 格式化为 ChatML
    python3 data_prep.py --step split         # Step 4: 拆分 train/val/test
    python3 data_prep.py --step all           # 一键全部执行
    python3 data_prep.py --step stats         # 查看统计信息
"""

import os
import re
import json
import random
import argparse
from datetime import datetime

# ─── 配置 ───
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CORPUS_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "huzi-corpus", "livestream")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "training_data")

# 质量筛选用的 LLM 配置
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

load_env(os.path.join(SCRIPT_DIR, ".env"))

# 从 huzi_prompt.py 加载 system prompt
from huzi_prompt import HUZI_SYSTEM_PROMPT

# ─── Step 1: 解析转录文件，切分对话段落 ───

def parse_transcript(filepath):
    """解析单个转录文件，返回 [(speaker, text), ...] 列表"""
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    utterances = []
    # 按行解析，识别 "户晨风：" 和 "某网友：" 开头的段落
    lines = content.split("\n")
    current_speaker = None
    current_text = []

    for line in lines:
        line = line.strip()
        if not line:
            # 空行：如果有积累的文本，保存
            if current_speaker and current_text:
                utterances.append((current_speaker, " ".join(current_text)))
                current_text = []
                current_speaker = None
            continue

        # 检测说话人标记
        huzi_match = re.match(r"^户晨风[：:](.+)", line)
        viewer_match = re.match(r"^某网友[：:](.+)", line)

        if huzi_match:
            # 保存之前的
            if current_speaker and current_text:
                utterances.append((current_speaker, " ".join(current_text)))
            current_speaker = "huzi"
            current_text = [huzi_match.group(1).strip()]
        elif viewer_match:
            if current_speaker and current_text:
                utterances.append((current_speaker, " ".join(current_text)))
            current_speaker = "viewer"
            current_text = [viewer_match.group(1).strip()]
        else:
            # 续行
            if current_speaker:
                current_text.append(line)

    # 最后一段
    if current_speaker and current_text:
        utterances.append((current_speaker, " ".join(current_text)))

    return utterances


def segment_conversations(utterances, min_turns=2, max_turns=8):
    """
    把 utterance 列表切分成独立的对话段落。

    对话边界判定：
    1. 户子说了"下一个"、"好，拜拜"、"再见"等结束语
    2. 户子突然回到读弹幕/感谢舰长模式（长段独白）
    3. 连续两个同一说话人的 utterance（说明换人了）
    """
    conversations = []
    current_conv = []

    end_markers = [
        "下一个", "好，拜拜", "拜拜", "再见", "好，再见", "祝你生活愉快",
        "自己走吧", "好了好了好了", "挂了", "好，挂了", "感谢啊",
        "来，请讲", "好，来", "来，下一个", "稍等",
    ]

    # 弹幕/独白检测模式
    danmu_patterns = [
        r"感谢.{1,10}总", r"感谢.{1,10}的舰长", r"xxxx",
        r"这个网友说", r"这个弹幕", r"来，我把连麦",
    ]

    for i, (speaker, text) in enumerate(utterances):
        current_conv.append((speaker, text))

        # 检测对话结束
        is_end = False

        if speaker == "huzi":
            # 检查结束语
            for marker in end_markers:
                if marker in text[-30:]:  # 只看末尾30字
                    is_end = True
                    break

            # 检查是否进入弹幕模式（长独白 + 感谢语）
            if len(text) > 200:
                for pattern in danmu_patterns:
                    if re.search(pattern, text):
                        is_end = True
                        break

        # 检查下一个是否同一说话人（可能换人了）
        if i + 1 < len(utterances):
            next_speaker = utterances[i + 1][0]
            if speaker == "huzi" and next_speaker == "huzi" and len(text) > 50:
                is_end = True

        if is_end and len(current_conv) >= min_turns:
            conversations.append(current_conv[:max_turns * 2])  # 限制最大轮数
            current_conv = []

    # 最后一段
    if len(current_conv) >= min_turns:
        conversations.append(current_conv[:max_turns * 2])

    return conversations


def conv_to_turns(conversation):
    """
    把 [(speaker, text), ...] 转成 user/assistant 轮次。
    合并连续的同一说话人的发言。
    """
    turns = []
    for speaker, text in conversation:
        role = "assistant" if speaker == "huzi" else "user"
        # 合并连续同角色
        if turns and turns[-1]["role"] == role:
            turns[-1]["content"] += " " + text
        else:
            turns.append({"role": role, "content": text})
    return turns


def filter_basic(turns):
    """基础过滤：去掉质量明显低的对话"""
    # 必须有至少一个 user 和一个 assistant
    has_user = any(t["role"] == "user" for t in turns)
    has_assistant = any(t["role"] == "assistant" for t in turns)
    if not has_user or not has_assistant:
        return False

    # assistant 回复总长度至少 20 字
    assistant_total = sum(len(t["content"]) for t in turns if t["role"] == "assistant")
    if assistant_total < 20:
        return False

    # 去掉纯感谢/口水话的对话
    assistant_text = " ".join(t["content"] for t in turns if t["role"] == "assistant")
    filler_patterns = [
        r"^好[，。]?$", r"^嗯[，。]?$", r"^感谢.{1,20}$",
        r"^好的?[，。]?再见$", r"^拜拜$",
    ]
    for pattern in filler_patterns:
        if re.match(pattern, assistant_text.strip()):
            return False

    # 去掉感谢舰长为主的内容
    if assistant_text.count("感谢") > 3:
        return False
    if "xxxx" in assistant_text:
        return False

    return True


def run_parse():
    """Step 1: 解析所有转录文件"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_conversations = []
    file_count = 0

    # 遍历所有月份目录
    for month_dir in sorted(os.listdir(CORPUS_DIR)):
        month_path = os.path.join(CORPUS_DIR, month_dir)
        if not os.path.isdir(month_path):
            continue

        for filename in sorted(os.listdir(month_path)):
            if not filename.endswith(".md"):
                continue
            filepath = os.path.join(month_path, filename)
            file_count += 1

            try:
                utterances = parse_transcript(filepath)
                conversations = segment_conversations(utterances)

                for conv in conversations:
                    turns = conv_to_turns(conv)
                    if filter_basic(turns):
                        # 确保第一个 turn 是 user
                        if turns[0]["role"] == "assistant":
                            turns = turns[1:]
                        if turns and turns[0]["role"] == "user":
                            all_conversations.append({
                                "source": filename,
                                "turns": turns,
                                "assistant_chars": sum(
                                    len(t["content"]) for t in turns if t["role"] == "assistant"
                                ),
                                "num_turns": len(turns),
                            })
            except Exception as e:
                print(f"  跳过 {filename}: {e}")

    # 保存
    output_path = os.path.join(OUTPUT_DIR, "parsed_conversations.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_conversations, f, ensure_ascii=False, indent=2)

    print(f"解析完成:")
    print(f"  转录文件: {file_count}")
    print(f"  提取对话段落: {len(all_conversations)}")
    print(f"  平均轮数: {sum(c['num_turns'] for c in all_conversations) / len(all_conversations):.1f}")
    print(f"  平均户子回复长度: {sum(c['assistant_chars'] for c in all_conversations) / len(all_conversations):.0f} 字")
    print(f"  保存到: {output_path}")

    # 长度分布
    lengths = [c["assistant_chars"] for c in all_conversations]
    lengths.sort()
    print(f"\n户子回复长度分布:")
    print(f"  <50字: {sum(1 for l in lengths if l < 50)}")
    print(f"  50-150字: {sum(1 for l in lengths if 50 <= l < 150)}")
    print(f"  150-300字: {sum(1 for l in lengths if 150 <= l < 300)}")
    print(f"  300-500字: {sum(1 for l in lengths if 300 <= l < 500)}")
    print(f"  >500字: {sum(1 for l in lengths if l >= 500)}")

    return all_conversations


# ─── Step 2: 质量筛选（LLM 打分） ───

def run_filter(max_samples=1500):
    """Step 2: 用 LLM 对对话质量打分，筛选 top N"""
    from openai import OpenAI
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import sys

    input_path = os.path.join(OUTPUT_DIR, "parsed_conversations.json")
    with open(input_path, encoding="utf-8") as f:
        conversations = json.load(f)

    print(f"待筛选对话: {len(conversations)}")

    # 如果对话数量已经不多，跳过 LLM 筛选
    if len(conversations) <= max_samples:
        print(f"对话数量 <= {max_samples}，跳过 LLM 筛选")
        output_path = os.path.join(OUTPUT_DIR, "filtered_conversations.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(conversations, f, ensure_ascii=False, indent=2)
        return conversations

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ.get("OPENROUTER_API_KEY", ""),
    )

    eval_model = "google/gemini-2.5-flash"

    def score_conversation(conv):
        """用 LLM 给对话打分 1-5"""
        dialogue = "\n".join(
            f"{'户子' if t['role'] == 'assistant' else '网友'}: {t['content']}"
            for t in conv["turns"]
        )

        prompt = f"""你是户晨风（户子）直播对话质量评估专家。请评估以下对话片段作为 fine-tuning 训练数据的质量。

对话：
{dialogue}

评分标准（1-5分）：
5分：强烈展现户子人格特色（毒舌、查户口、安卓碾压、类比杀招、掏心掏肺等），内容有实质，是极好的训练样本
4分：较好地展现户子风格，有一定特色和内容
3分：普通对话，户子有回应但没什么特色
2分：口水话较多，户子回应平淡
1分：纯口水话/感谢/无实质内容

请只输出一个数字（1-5），不要输出其他内容。"""

        try:
            resp = client.chat.completions.create(
                model=eval_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=5,
            )
            score_text = resp.choices[0].message.content.strip()
            score = int(re.search(r"[1-5]", score_text).group())
            return score
        except Exception:
            return 3  # 默认中等分

    # 并发打分
    print(f"开始 LLM 质量打分（模型: {eval_model}）...")
    sys.stdout.flush()

    scored = []
    with ThreadPoolExecutor(max_workers=20) as executor:
        futures = {executor.submit(score_conversation, conv): i for i, conv in enumerate(conversations)}
        done = 0
        for future in as_completed(futures):
            idx = futures[future]
            score = future.result()
            conversations[idx]["quality_score"] = score
            scored.append(conversations[idx])
            done += 1
            if done % 100 == 0:
                print(f"  [{done}/{len(conversations)}] 已打分")
                sys.stdout.flush()

    # 按分数排序，取 top N
    scored.sort(key=lambda x: x.get("quality_score", 0), reverse=True)
    filtered = scored[:max_samples]

    # 统计
    score_dist = {}
    for c in scored:
        s = c.get("quality_score", 0)
        score_dist[s] = score_dist.get(s, 0) + 1

    print(f"\n质量分布:")
    for s in sorted(score_dist.keys(), reverse=True):
        print(f"  {s}分: {score_dist[s]} ({score_dist[s]/len(scored)*100:.1f}%)")

    print(f"\n筛选结果: {len(scored)} → {len(filtered)}")

    output_path = os.path.join(OUTPUT_DIR, "filtered_conversations.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(filtered, f, ensure_ascii=False, indent=2)
    print(f"保存到: {output_path}")

    return filtered


# ─── Step 3: 格式化为 ChatML ───

def run_format():
    """Step 3: 转换为 ChatML 训练格式"""
    input_path = os.path.join(OUTPUT_DIR, "filtered_conversations.json")
    if not os.path.exists(input_path):
        input_path = os.path.join(OUTPUT_DIR, "parsed_conversations.json")

    with open(input_path, encoding="utf-8") as f:
        conversations = json.load(f)

    # 精简版 system prompt（训练用，不需要太长）
    training_system_prompt = (
        "你是户晨风（户子），1998年生，江苏镇江，高中学历。"
        "汽修工出身，后做私募研究员，2022年私募失败被迫做自媒体。"
        "巅峰抖音9370万粉。你现在在直播间跟观众连麦。"
        "性格犀利毒舌，自称户子或小户，称呼别人x总。"
        "纯文字回复，像真人连麦一样说话。"
    )

    chatml_data = []
    for conv in conversations:
        messages = [{"role": "system", "content": training_system_prompt}]
        for turn in conv["turns"]:
            messages.append({"role": turn["role"], "content": turn["content"]})

        chatml_data.append({"messages": messages})

    output_path = os.path.join(OUTPUT_DIR, "chatml_all.jsonl")
    with open(output_path, "w", encoding="utf-8") as f:
        for item in chatml_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"ChatML 格式化完成:")
    print(f"  总对话数: {len(chatml_data)}")
    print(f"  保存到: {output_path}")

    # 统计 token 估算
    total_chars = sum(
        sum(len(m["content"]) for m in item["messages"])
        for item in chatml_data
    )
    est_tokens = total_chars / 1.5  # 中文约 1.5 字/token
    print(f"  总字符数: {total_chars:,}")
    print(f"  估算 token 数: {est_tokens:,.0f}")

    return chatml_data


# ─── Step 4: 拆分 train/val/test ───

def run_split(train_ratio=0.85, val_ratio=0.10, test_ratio=0.05):
    """Step 4: 拆分数据集"""
    input_path = os.path.join(OUTPUT_DIR, "chatml_all.jsonl")

    with open(input_path, encoding="utf-8") as f:
        data = [json.loads(line) for line in f]

    # 打乱顺序
    random.seed(42)
    random.shuffle(data)

    n = len(data)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_data = data[:n_train]
    val_data = data[n_train:n_train + n_val]
    test_data = data[n_train + n_val:]

    # 保存
    for name, subset in [("train", train_data), ("val", val_data), ("test", test_data)]:
        path = os.path.join(OUTPUT_DIR, f"{name}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for item in subset:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"数据集拆分完成:")
    print(f"  训练集: {len(train_data)} ({len(train_data)/n*100:.1f}%)")
    print(f"  验证集: {len(val_data)} ({len(val_data)/n*100:.1f}%)")
    print(f"  测试集: {len(test_data)} ({len(test_data)/n*100:.1f}%)")
    print(f"  保存到: {OUTPUT_DIR}/{{train,val,test}}.jsonl")


# ─── Stats ───

def run_stats():
    """查看各阶段数据统计"""
    print("=" * 60)
    print("数据准备状态")
    print("=" * 60)

    for name, filename in [
        ("Step 1 - 解析", "parsed_conversations.json"),
        ("Step 2 - 筛选", "filtered_conversations.json"),
        ("Step 3 - ChatML", "chatml_all.jsonl"),
    ]:
        path = os.path.join(OUTPUT_DIR, filename)
        if os.path.exists(path):
            if filename.endswith(".jsonl"):
                with open(path) as f:
                    count = sum(1 for _ in f)
            else:
                with open(path) as f:
                    count = len(json.load(f))
            size = os.path.getsize(path)
            print(f"  {name}: {count} 条 ({size/1024:.1f} KB)")
        else:
            print(f"  {name}: 未完成")

    for name in ["train", "val", "test"]:
        path = os.path.join(OUTPUT_DIR, f"{name}.jsonl")
        if os.path.exists(path):
            with open(path) as f:
                count = sum(1 for _ in f)
            print(f"  Step 4 - {name}: {count} 条")

    print()


# ─── Main ───

def main():
    parser = argparse.ArgumentParser(description="户子 LoRA 数据准备")
    parser.add_argument("--step", required=True,
                        choices=["parse", "filter", "format", "split", "all", "stats"],
                        help="执行哪个步骤")
    parser.add_argument("--max-samples", type=int, default=1500,
                        help="筛选后保留的最大样本数（默认1500）")
    args = parser.parse_args()

    if args.step == "parse" or args.step == "all":
        print("\n" + "=" * 60)
        print("Step 1: 解析转录文件，切分对话段落")
        print("=" * 60)
        run_parse()

    if args.step == "filter" or args.step == "all":
        print("\n" + "=" * 60)
        print("Step 2: LLM 质量筛选")
        print("=" * 60)
        run_filter(max_samples=args.max_samples)

    if args.step == "format" or args.step == "all":
        print("\n" + "=" * 60)
        print("Step 3: 格式化为 ChatML")
        print("=" * 60)
        run_format()

    if args.step == "split" or args.step == "all":
        print("\n" + "=" * 60)
        print("Step 4: 拆分 train/val/test")
        print("=" * 60)
        run_split()

    if args.step == "stats":
        run_stats()


if __name__ == "__main__":
    main()
