import json
import re
import os

root_path = 'scores_agent/social_media_question_answering'
output_root = 'scores_agent_new/social_media_question_answering'


# ======================
# 第一阶段：计算并保存
# ======================
for file_path in os.listdir(root_path):

    json_path = os.path.join(root_path, file_path)

    with open(json_path, "r", encoding="utf8") as f:
        data = json.load(f)

    results = {}

    for topic, value in data.items():

        if topic in results:
            continue

        result = re.findall(r"\d+", value)
        assert len(result) == 1, f"Bad results {result} of {file_path}"

        age = sum(int(x) for x in result) / len(result) * 20
        results[topic] = age

    output_file = os.path.join(output_root, file_path)

    with open(output_file, "w", encoding="utf8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)


# ======================
# 第二阶段：重新读取output
# ======================
for file_path in os.listdir(output_root):

    json_path = os.path.join(output_root, file_path)

    with open(json_path, "r", encoding="utf8") as f:
        data = json.load(f)

    first_100 = list(data.values())[:]


    avg_score = sum(first_100) / len(first_100)

    print(f"{file_path}: {avg_score}")