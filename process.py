import os
import re
import json
import codecs
import random
import pandas as pd
from tqdm import tqdm
from collections import defaultdict
from sklearn.model_selection import train_test_split  # 新增导入


class ProcessaptData:
    def __init__(self):
        self.data_path = "./data/apt/"
        self.train_file = self.data_path + "ori_data/apt_train.json"
        self.dev_file = self.data_path + "ori_data/apt_dev.json"
        self.test_file = self.data_path + "ori_data/apt_test2.json"
        self.schema_file = self.data_path + "ori_data/apt_event_schema.json"

    def split_data(self, input_file, output_dir, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, random_state=42):
        """
        将数据按比例划分为训练集、验证集和测试集

        参数:
            input_file: 输入文件路径
            output_dir: 输出目录
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            test_ratio: 测试集比例
            random_state: 随机种子
        """
        # 读取数据
        with open(input_file, "r", encoding='utf-8') as fp:
            lines = fp.readlines()

        # 第一次划分：分离出训练集和临时集（测试+验证）
        train_data, temp_data = train_test_split(
            lines,
            test_size=(val_ratio + test_ratio),
            random_state=random_state
        )

        # 第二次划分：将临时集分为验证集和测试集
        val_data, test_data = train_test_split(
            temp_data,
            test_size=test_ratio / (val_ratio + test_ratio),
            random_state=random_state
        )

        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)

        # 写入训练集
        with open(os.path.join(output_dir, "train.txt"), "w", encoding='utf-8') as f:
            f.writelines(train_data)

        # 写入验证集
        with open(os.path.join(output_dir, "val.txt"), "w", encoding='utf-8') as f:
            f.writelines(val_data)

        # 写入测试集
        with open(os.path.join(output_dir, "test.txt"), "w", encoding='utf-8') as f:
            f.writelines(test_data)

        print(f"数据划分完成:")
        print(f"训练集: {len(train_data)}条 ({len(train_data) / len(lines):.0%})")
        print(f"验证集: {len(val_data)}条 ({len(val_data) / len(lines):.0%})")
        print(f"测试集: {len(test_data)}条 ({len(test_data) / len(lines):.0%})")

    def get_ner_data(self, in_file, out_file, mode=""):
        # 你原有的NER数据处理代码保持不变
        with open(in_file, "r", encoding='utf-8') as fp:
            data = fp.read().strip().split("\n")
        res = []
        labels = set()
        for d in data:
            try:
                d = json.loads(d)  # 使用 json.loads 替代 eval
                text = d["text"]
                event_list = d["event_list"]

                # 检查 text 是否为空
                if not text:
                    print(f"Skipping empty text for id: {d['id']}")
                    continue

                tmp = {}
                tmp["id"] = d["id"]
                tmp["text"] = [i for i in text]
                tmp["labels"] = ["O"] * len(text)

                for event in event_list:
                    trigger = event.get("trigger", "")
                    event_type = event.get("event_type", "")
                    trigger_start = event.get("trigger_start_index", -1)

                    # 检查 trigger 是否有效
                    if not trigger or trigger_start < 0 or trigger_start >= len(text):
                        print(f"Invalid trigger for id: {d['id']}, event: {event}")
                        continue

                    trigger_end = trigger_start + len(trigger)

                    # 边界检查
                    if trigger_end > len(text):
                        print(f"Trigger out of range for id: {d['id']}, text: {text}, trigger: {trigger}")
                        continue

                    # 标记 B- 和 I-
                    tmp["labels"][trigger_start] = "B-" + event_type.replace("-", "_")
                    for i in range(trigger_start + 1, trigger_end):
                        tmp["labels"][i] = "I-" + event_type.replace("-", "_")

                res.append(tmp)

            except Exception as e:
                print(f"Error processing data: {d}, error: {e}")

        # 写入输出文件
        with open(out_file, "w", encoding='utf-8') as fp:
            for item in res:
                fp.write(json.dumps(item, ensure_ascii=False) + "\n")

    def get_re_data(self, in_file, out_file, mode=""):
        # 你原有的RE数据处理代码保持不变
        with open(in_file, "r", encoding="utf-8") as fp:
            data = fp.read().strip().split("\n")
        res = []
        labels = set()
        for d in data:
            d = eval(d)
            text = d["text"]
            event_list = d["event_list"]
            for event in event_list:
                trigger = event["trigger"]
                event_type = event["event_type"]
                event_type = event_type.replace("-", "_")
                arguments = event["arguments"]
                event_tmp = {}
                for argument in arguments:
                    role = argument["role"]
                    prompt = event_type + "的" + role
                    tmp = {}
                    tmp["id"] = d["id"]
                    tmp["text"] = [i for i in text]
                    argument_text = argument["argument"]
                    argument_start = argument["argument_start_index"]
                    argument_end = argument_start + len(argument_text) - 1
                    if prompt not in event_tmp:
                        event_tmp[prompt] = {}
                        tmp["start"] = [0] * len(text)
                        tmp["end"] = [0] * len(text)
                        tmp["start"][argument_start] = 1
                        tmp["end"][argument_end] = 1
                        tmp["prompt"] = prompt
                        event_tmp[prompt] = tmp
                    else:
                        event_tmp[prompt]["start"][argument_start] = 1
                        event_tmp[prompt]["end"][argument_end] = 1
                for k, v in event_tmp.items():
                    res.append(v)

        with open(out_file, "w", encoding="utf-8") as fp:
            fp.write("\n".join([json.dumps(d, ensure_ascii=False) for d in res]))

        if mode == "train":
            with open(self.schema_file, "r", encoding="utf-8") as fp:
                schema = fp.read().strip().split("\n")
            rels = {}
            for s in schema:
                s = eval(s)
                event_type = s["event_type"].replace("-", "_")
                rels[event_type] = []
                role_list = s["role_list"]
                for role in role_list:
                    rels[event_type].append(role["role"])

            with open(os.path.join(self.data_path, "re_data/rels.txt"), "w") as fp:
                json.dump(rels, fp, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    processGdcqData = ProcessaptData()

    # 首先将原始数据划分为训练集、验证集和测试集
    processGdcqData.split_data(
        processGdcqData.train_file,
        "./data/apt/split_data/"
    )

    # 然后处理NER数据
    processGdcqData.get_ner_data("./data/apt/split_data/train.txt", "./data/apt/ner_data/train.txt", "train")
    processGdcqData.get_ner_data("./data/apt/split_data/val.txt", "./data/apt/ner_data/dev.txt", "dev")
    processGdcqData.get_ner_data("./data/apt/split_data/test.txt", "./data/apt/ner_data/test.txt", "test")

    # 然后处理RE数据
    processGdcqData.get_re_data("./data/apt/split_data/train.txt", "./data/apt/re_data/train.txt", "train")
    processGdcqData.get_re_data("./data/apt/split_data/val.txt", "./data/apt/re_data/dev.txt", "dev")
    processGdcqData.get_re_data("./data/apt/split_data/test.txt", "./data/apt/re_data/test.txt", "test")