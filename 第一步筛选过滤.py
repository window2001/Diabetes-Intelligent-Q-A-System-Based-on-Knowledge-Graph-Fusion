# -*- coding: utf-8 -*-
import os
import json
import openai
import numpy as np
import faiss
from tqdm import tqdm
from openai import OpenAI
from PyPDF2 import PdfReader

###################################
# 1. 初始化 GPT 客户端
###################################
openai_api_key = "sk-aRjOB9eEVzi0VsTt452d5b8d5e8445629772D05469EdC838"  # 这里填你的 API Key
openai_base_url = "https://api.gptapi.us/v1/chat/completions"  # 如果有自定义地址或代理，请修改

client = OpenAI(
    api_key=openai_api_key,
    base_url=openai_base_url,
)

def extract_braces_content(s):
    """
    Extract content within the outermost braces.
    """
    return s[s.find('['): s.rfind(']') + 1] if '[' in s and ']' in s else s  # Modified to return original content to prevent errors

# 这是你给出的 GPT 对话调用形式，不做任何改动
def call_gpt(system_prompt, user_prompt, temperature=0.2, max_tokens=2000):
    response = client.chat.completions.create(
        model="gpt-4o-mini",  # 如果你没有这个模型权限，可以尝试 "gpt-3.5-turbo" 等
        temperature=temperature,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
    )
    answer = response.choices[0].message.content
    return answer

###################################
# 额外：记录解析失败的情况
###################################
unparsed_records = []  # 用于保存无法解析/反射仍失败的数据


###################################
# 2. 读取并合并四个对齐后的三元组文件
###################################
json_files = [
    "./data/data1_triplets_aligned.json",
    "./data/data2_triplets_aligned.json",
    "./data/data3_triplets_aligned.json",
    "./data/data4_triplets_aligned.json"
]

all_triplets = []
for fpath in json_files:
    if os.path.exists(fpath):
        with open(fpath, "r", encoding="utf-8") as f:
            data = json.load(f)
            # data 是一个列表，每个元素形如 [h, r, t]
            for tri in data:
                if isinstance(tri, list) and len(tri) == 3:
                    all_triplets.append(tri)
    else:
        print(f"文件不存在: {fpath}")

print(f"共读取三元组数量: {len(all_triplets)}")

###################################
# 【新增】敏感词过滤: 去掉含有“阴道”的三元组
###################################
filtered_for_sens = []
for tri in all_triplets:
    h, r, t = tri
    # 如果三元组任意元素包含“阴道”，就跳过
    if "阴道" not in h and "阴道" not in r and "阴道" not in t:
        filtered_for_sens.append(tri)

all_triplets = filtered_for_sens
print(f"过滤掉敏感词后三元组数量: {len(all_triplets)}")


###################################
# 3. 分批次调用 GPT 过滤，仅保留与糖尿病相关的三元组
###################################

BATCH_SIZE = 50  # 每次最多处理多少条三元组，避免 Prompt 过长

filtered_triplets = []  # 存放筛选后的三元组

def build_filter_prompt(batch_triplets):
    """
    构造一个 user_prompt，
    让GPT只返回与糖尿病相关的三元组。
    要求GPT输出 JSON 数组形式。
    """
    text = []
    for idx, tri in enumerate(batch_triplets, start=1):
        h, r, t = tri
        text.append(f"{idx}. [\"{h}\", \"{r}\", \"{t}\"]")
    joined_text = "\n".join(text)

    # Prompt 示例：
    user_prompt = f"""
以下是一些三元组 [h, r, t]。请你根据医学常识和上下文，筛选出与“糖尿病”(或血糖问题、胰岛素、DM等密切相关) 的三元组，返回 JSON 列表。
若一个三元组与糖尿病无关，请直接排除。

请确保返回格式形如：
{
  ["head1", "rel1", "tail1"],
  ...
}

以下是待判断的三元组:
{joined_text}
"""
    return user_prompt

system_prompt_filter = "你是一个专门处理糖尿病领域知识的专家，能判断一条信息是否与糖尿病相关。"

# 分批处理
for start in range(0, len(all_triplets), BATCH_SIZE):
    end = start + BATCH_SIZE
    batch = all_triplets[start:end]
    user_prompt = build_filter_prompt(batch)

    # 调用 GPT
    gpt_answer = call_gpt(system_prompt_filter, user_prompt, temperature=0.0, max_tokens=1500)

    # 解析 GPT 返回的 JSON
    try:
        # 期望 GPT 返回的是一个JSON数组
        print('分批处理')
        new_triplets = json.loads(extract_braces_content(gpt_answer))
        print(new_triplets)
        # 验证一下
        for tri in new_triplets:
            if isinstance(tri, list) and len(tri) == 3:
                filtered_triplets.append(tri)
    except Exception as e1:
        reflection_prompt = """
        上面的输出并不能被正确解析为JSON数组，请只输出JSON数组格式的三元组列表。
        """
        reflection_response = client.chat.completions.create(
            model="gpt-4o",
            temperature=0.0,
            max_tokens=2000,
            messages=[
                {"role": "system", "content":  user_prompt},
                {"role": "assistant", "content": gpt_answer},
                {"role": "user", "content": reflection_prompt}
            ]
        )
        reflection_out = reflection_response.choices[0].message.content
        try:
            # 注意 reflection_out 也需要 json.loads
            new_triplets_ref = json.loads(extract_braces_content(reflection_out))
            print('reflection后的')
            print(new_triplets_ref)
            for tri in new_triplets_ref:
                if isinstance(tri, list) and len(tri) == 3:
                    filtered_triplets.append(tri)
        except Exception as e2:
            unparsed_records.append(reflection_out)

    ## 新增写入操作：每处理完一次 batch，就把当前结果写回 JSON
    with open("triplets_diabetes_filtered.json", "w", encoding="utf-8") as f:
        json.dump(filtered_triplets, f, ensure_ascii=False, indent=2)
    print(f"已实时更新 triplets_diabetes_filtered.json, 当前数量: {len(filtered_triplets)}")


print(f"筛选后（糖尿病相关）的三元组数: {len(filtered_triplets)}")

# 如果你还想在整个循环结束后，再写一次也可以：
# with open("triplets_diabetes_filtered.json", "w", encoding="utf-8") as f:
#     json.dump(filtered_triplets, f, ensure_ascii=False, indent=2)
# print("最终写入 triplets_diabetes_filtered.json")

print("处理完成。")
