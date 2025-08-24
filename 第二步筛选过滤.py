# -*- coding: utf-8 -*-
import os
import json
import openai
from openai import OpenAI

###################################
# 0. 准备 GPT 客户端
###################################
# openai_api_key = "sk-aRjOB9eEVzi0VsTt452d5b8d5e8445629772D05469EdC838"
# openai_base_url = "https://api.gptapi.us/v1/chat/completions"

openai_api_key = "sk-9Zn6qGk9w0f3U522FkGQYTTthWVuEN1bWFSUWrf1OprpJC48"
openai_base_url = "https://xiaoai.plus/v1"

client = OpenAI(
    api_key=openai_api_key,
    base_url=openai_base_url,
)

###################################
# 1. 工具函数
###################################
def extract_braces_content(s):
    """
    尝试从字符串中提取最外层的 [ ... ] 以便 json.loads。
    如果没找到就返回原文。(可根据你实际情况改进正则等)
    """
    if '[' in s and ']' in s:
        return s[s.find('['): s.rfind(']') + 1]
    return s

def call_gpt(system_prompt, user_prompt, temperature=0.2, max_tokens=2000, model="gpt-4o"):
    """
    统一的 GPT 调用。
    """
    response = client.chat.completions.create(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
    )
    return response.choices[0].message.content

###################################
# 2. 构造分类三元组 (s, r, o) 的 Prompt
###################################
def build_classify_sro_prompt(batch_triplets):
    """
    对 batch_triplets 中的每条 [s, r, o] 做分类：
    分别给 s, r, o 打标签
    期望 GPT 输出 JSON 数组，每个元素形如：
    ["s_text", "s_label", "r_text", "r_label", "o_text", "o_label"]
    """
    lines = []
    for idx, (s, p, o) in enumerate(batch_triplets, start=1):
        lines.append(f'{idx}. ["{s}", "{p}", "{o}"]')
    joined_text = "\n".join(lines)
    user_prompt = f"""
    你是一个医学知识图谱分类助手。下面有一些三元组 [subject, predicate, object]，都与糖尿病相关。
    请分别对三元组中的 subject、predicate、object 进行更加细致的分类，并按以下约定输出 JSON 数组。
    
    ---
    
    【分类标签】
    
    1. subject（主体）类型可选值：
       - Disease        (疾病，如“糖尿病”、“脑梗塞”、“慢性肾病”)
       - Symptom        (症状/体征，如“头痛”、“失眠”、“心悸”)
       - Drug           (药品/化学制剂，如“二甲双胍”、“阿司匹林”、“胰岛素”)
       - Procedure      (手术/操作类，如“移植术”、“搭桥术”、“清创手术”)
       - Lifestyle      (生活方式，如“运动疗法”、“饮食控制”、“戒烟”)
       - Person         (人群/角色，如“糖尿病患者”、“老人”、“孕妇”)
       - Test           (检测/指标，如“空腹血糖”、“糖化血红蛋白”、“血脂检测”)
       - Device         (医疗设备/器械，如“胰岛素泵”、“血糖仪”、“心电监护仪”)
       - Numeric        (数值/测量数据，如“5.6mmol/L”、“10年”、“120mg/dL”)
       - DateTime       (时间相关，如“术后3天”、“2019年10月”、“5年前”)
       - Anatomy        (解剖部位，如“下肢血管”、“肝脏”、“视网膜”)
       - Others         (以上均不适合时，再用此)
    
    2. predicate（关系）类型可选值：
       - Cause          (病因关系，如“引发”、“导致”、“可能导致”)
       - Concomitant    (并发/伴随，如“伴有”、“并发”)
       - Treatment      (治疗相关，如“治疗”、“服用”、“注射”、“使用”)
       - TestRelation   (检测/检查结果，如“检出”、“数值为”、“测量”、“监测”)
       - Prevention     (预防干预，如“预防”、“避免”、“减轻”)
       - Worsen         (加重/恶化，如“恶化”、“加重”、“并发”)
       - Improve        (改善/缓解，如“改善”、“缓解”、“好转”)
       - Comparison     (对比，如“高于”、“低于”、“优于”、“好于”)
       - LocationRelation (部位/解剖关系，如“位于”、“分布于”、“累及”)
       - Association    (关联/相关性，如“相关”、“关联”、“有关系”)
       - Others         (以上均不适合时，再用此)
    
    3. object（客体）类型可选值：
       - Disease
       - Symptom
       - Drug
       - Procedure
       - Lifestyle
       - Person
       - Test
       - Device
       - Numeric
       - DateTime
       - Anatomy
       - Others
       (若需要，你也可加“Outcome”、“Severity”等标签)
    
    ---
    
    【输出格式要求】
    
    请输出一个**纯 JSON 数组**，每个元素对应一条三元组，形如：
    \[
      "subject原文",      // 与输入保持一致
      "subject类型",      // 从上面类型集中择一
      "predicate原文",    // 与输入保持一致
      "predicate类型",    // 从上面类型集中择一
      "object原文",       // 与输入保持一致
      "object类型"        // 从上面类型集中择一
    \]
    
    **不要添加额外解释、不要使用三重反引号**，只需输出 JSON 数组即可。
    
    ---
    
    【几点说明】
    
    - 若不确定具体类型，请尽量选择**最接近**的已有标签，而不要轻易使用 “Others”；
    - 如果出现“疗法”、“康复”、“护理”等内容，可以考虑归到 `Lifestyle` 或 `Procedure`（如是具体手术）。
    - 数值或区间最好归 `Numeric`，日期/时间则归 `DateTime`，医疗器械设备归 `Device`。
    - 症状和体征只要能归纳到 Symptom，就尽量不用 `Others`。
    
    【示例】
    比如：
    \[
      ["糖尿病微创手术", "Procedure", "并发", "Concomitant", "心肌梗塞", "Disease"],
      ["二甲双胍", "Drug", "治疗", "Treatment", "糖尿病", "Disease"],
      ["足部", "Anatomy", "出现", "Others", "溃疡", "Symptom"]
    \]
      
    ---
    
    以下是待分类的三元组：
    {joined_text}
    """




    
    return user_prompt

###################################
# 3. 示例主逻辑：对 filtered_triplets 做分类
###################################
def classify_sro_triplets(filtered_triplets, batch_size=50):
    """
    分批把 [s, r, o] 提交给 GPT 做分类，
    若第一次解析失败则 reflection，
    最终返回一个大列表 classified_sro, 
    其中每项是 [s, s_label, r, r_label, o, o_label]。
    """
    unparsed_records = []  # 记录 reflection 后还失败的回复
    classified_sro = []

    # 目标输出文件（可根据需要改名）
    output_file = "triplets_diabetes_classified_sro.json"

    for start in range(0, len(filtered_triplets), batch_size):
        end = start + batch_size
        batch = filtered_triplets[start:end]

        # 构造 Prompt
        user_prompt = build_classify_sro_prompt(batch)

        # 第一次调用
        gpt_answer = call_gpt(
            system_prompt="你是一个医学知识图谱助手，请分别对subject, predicate, object打标签。",
            user_prompt=user_prompt,
            temperature=0.0,
            max_tokens=1500
        )

        # 尝试解析
        try:
            new_items = json.loads(extract_braces_content(gpt_answer))
            print("第一次解析：", new_items)
            for it in new_items:
                if isinstance(it, list) and len(it) == 6:
                    classified_sro.append(it)
        except Exception as e1:
            # 第一次解析失败 -> reflection
            reflection_prompt = """
你输出的内容无法被 json.loads 解析为 JSON 数组，请重新以纯 JSON 数组格式输出。
每个元素形如: ["subject文本","subject类型","predicate文本","predicate类型","object文本","object类型"]。
"""
            reflection_answer = client.chat.completions.create(
                model="gpt-4o-mini",
                temperature=0.0,
                max_tokens=1500,
                messages=[
                    {"role": "system", "content": user_prompt},
                    {"role": "assistant", "content": gpt_answer},
                    {"role": "user", "content": reflection_prompt}
                ]
            ).choices[0].message.content

            try:
                new_items_ref = json.loads(extract_braces_content(reflection_answer))
                print("再次解析：", new_items_ref)
                for it in new_items_ref:
                    if isinstance(it, list) and len(it) == 6:
                        classified_sro.append(it)
            except Exception as e2:
                # reflection 也失败 -> 记录
                unparsed_records.append({
                    "stage": "classify_sro",
                    "batch_prompt": user_prompt,
                    "original_answer": gpt_answer,
                    "reflection_answer": reflection_answer,
                    "err_first": str(e1),
                    "err_reflection": str(e2),
                })

        # ============== 动态保存：将最新的分类结果实时写入文件 =============
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(classified_sro, f, ensure_ascii=False, indent=2)
        print(f"已处理批次 {start}-{end}，当前累计分类三元组数量: {len(classified_sro)}")
        print(f"已实时写入 {output_file}\n")

    return classified_sro, unparsed_records

###################################
# 4. 用法示例
###################################
if __name__ == "__main__":

    # 例如先从 triplets_diabetes_filtered.json 读
    with open("triplets_diabetes_filtered.json","r",encoding="utf-8") as f:
        all_triplets = json.load(f)
    print("读取到待分类三元组数量:", len(all_triplets))

    # 新增起初敏感词###################################
    # 定义需要过滤的敏感词列表
    sensitive_words = ["阴道", "射精"]  # 可以继续添加更多词汇
    
    filtered_triplets = []
    for tri in all_triplets:
        h, r, t = tri
        # 判断三元组任意元素中是否含有敏感词
        if not any(word in h for word in sensitive_words) \
           and not any(word in r for word in sensitive_words) \
           and not any(word in t for word in sensitive_words):
            filtered_triplets.append(tri)

    filtered_triplets11 = filtered_triplets[11191:]
    print('从11191开始')
    print('剩余多少长度', len(filtered_triplets11))
    classified_sro, unparsed = classify_sro_triplets(filtered_triplets11, batch_size=50)

    print("分类完成，共解析到:", len(classified_sro), "条。")
    if unparsed:
        print("有", len(unparsed), "条解析/reflection仍失败，已记录 unparsed。")
    else:
        print("所有批次均解析成功！")

    print("最终已写入 triplets_diabetes_classified_sro.json。")
