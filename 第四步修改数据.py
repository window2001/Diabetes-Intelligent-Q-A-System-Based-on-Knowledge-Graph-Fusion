# -*- coding: utf-8 -*-
import json
import csv

# 配置
JSON_FILE = "all_data.json"  # 你的六元组JSON文件
CSV_FILE = "data_1.csv"                              # 生成的CSV文件

def main():
    # 1. 读取 JSON
    with open(JSON_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)  # data 是一个列表，每个元素形如 ["脑梗塞","Disease","伴有","Concomitant","糖尿病","Disease"]

    # 2. 写 CSV
    # 目标列顺序: entity1_name, entity1_type, relation_type, entity2_name, entity2_type
    # 注意：在 JSON 里有 6 项 [s, s_label, p, p_label, o, o_label]
    # 我们要选好哪一列作为 relation_type。这里示例用 p_label (分类后的关系类型)
    with open(CSV_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        # 写表头（如果和 CSVImporter 里 next(reader) 跳过了标题行对应的话，可以保留或去除）
        writer.writerow(["entity1_name","entity1_type","relation_type","entity2_name","entity2_type"])

        for item in data:
            if len(item) != 6:
                # 如果格式不匹配就跳过
                print("Skipping invalid item:", item)
                continue
            s_text, s_label, p_text, p_label, o_text, o_label = item

            # 这里把 p_label 当作关系类型
            # 如果想用 p_text 当关系类型，也可以改成 relation_type = p_text
            relation_type = p_label

            row = [
                s_text,
                s_label,
                relation_type,
                o_text,
                o_label
            ]
            writer.writerow(row)

    print(f"已读取 {JSON_FILE}, 生成 {CSV_FILE} 完成!")

if __name__ == "__main__":
    main()
