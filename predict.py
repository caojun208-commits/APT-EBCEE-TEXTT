import os
import json
import torch
import numpy as np
from collections import namedtuple
from seqeval.metrics.sequence_labeling import get_entities
from transformers import BertTokenizer

# 需要你实现/训练好的模型
from model import BertNer, BertRe, BertEventTypeClassifier, BertTriggerExtractor


def get_args(args_path, args_name=None):
    """读取配置文件，转为不可修改的namedtuple"""
    with open(args_path, "r") as fp:
        args_dict = json.load(fp)
    args = namedtuple(args_name, args_dict.keys())(*args_dict.values())
    return args


class DueePredictor:
    def __init__(self, data_name):
        self.data_name = data_name

        # ====================
        # 加载 NER & RE 配置
        # ====================
        self.ner_args = get_args(os.path.join("./checkpoint/{}/".format(data_name), "ner_args.json"), "ner_args")
        self.re_args = get_args(os.path.join("./checkpoint/{}/".format(data_name), "re_args.json"), "re_args")

        # id2label
        self.ner_id2label = {int(k): v for k, v in self.ner_args.id2label.items()}
        self.tokenizer = BertTokenizer.from_pretrained(self.ner_args.bert_dir)
        self.max_seq_len = self.ner_args.max_seq_len
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ====================
        # 加载 NER 模型
        # ====================
        self.ner_model = BertNer(self.ner_args)
        self.ner_model.load_state_dict(torch.load(os.path.join(self.ner_args.output_dir, "pytorch_model_ner.bin")))
        self.ner_model.to(self.device)

        # ====================
        # 加载 RE 模型
        # ====================
        self.re_model = BertRe(self.re_args)
        self.re_model.load_state_dict(torch.load(os.path.join(self.re_args.output_dir, "pytorch_model_re.bin")))
        self.re_model.to(self.device)

        # ====================
        # 加载 事件类型检测模型
        # ====================
        self.event_type_model = BertEventTypeClassifier(self.ner_args)
        self.event_type_model.load_state_dict(torch.load(os.path.join(self.ner_args.output_dir, "pytorch_model_event_type.bin")))
        self.event_type_model.to(self.device)

        # ====================
        # 加载 触发词抽取模型
        # ====================
        self.trigger_model = BertTriggerExtractor(self.ner_args)
        self.trigger_model.load_state_dict(torch.load(os.path.join(self.ner_args.output_dir, "pytorch_model_trigger.bin")))
        self.trigger_model.to(self.device)

        # ====================
        # 加载事件 schema
        # ====================
        with open(os.path.join(self.re_args.data_path, "rels.txt"), "r") as fp:
            self.rels = json.load(fp)
            print("Loaded event schema:", self.rels)

    # -------------------------
    # 工具方法：构造输入
    # -------------------------
    def ner_tokenizer(self, text):
        text = text[:self.max_seq_len - 2]
        text = ["[CLS]"] + [i for i in text] + ["[SEP]"]
        tmp_input_ids = self.tokenizer.convert_tokens_to_ids(text)
        input_ids = tmp_input_ids + [0] * (self.max_seq_len - len(tmp_input_ids))
        attention_mask = [1] * len(tmp_input_ids) + [0] * (self.max_seq_len - len(tmp_input_ids))
        input_ids = torch.tensor(np.array([input_ids]))
        attention_mask = torch.tensor(np.array([attention_mask]))
        return input_ids, attention_mask

    def re_tokenizer(self, text, prompt):
        pre_length = 3 + len(prompt)
        text = text[:self.max_seq_len - pre_length]
        text = list(text)
        prompt = list(prompt)
        tmp_input_ids = ["[CLS]"] + prompt + ["[SEP]"] + text + ["[SEP]"]
        tmp_input_ids = self.tokenizer.convert_tokens_to_ids(tmp_input_ids)
        input_ids = tmp_input_ids + [0] * (self.max_seq_len - len(tmp_input_ids))
        attention_mask = [1] * len(tmp_input_ids) + [0] * (self.max_seq_len - len(tmp_input_ids))
        token_type_ids = [0] * self.max_seq_len
        input_ids = torch.tensor(np.array([input_ids]))
        token_type_ids = torch.tensor(np.array([token_type_ids]))
        attention_mask = torch.tensor(np.array([attention_mask]))
        return input_ids, attention_mask, token_type_ids

    # -------------------------
    # 模块1：事件类型检测
    # -------------------------
    def event_type_predict(self, text):
        inputs = self.tokenizer(text, return_tensors="pt",
                                max_length=self.max_seq_len,
                                truncation=True, padding="max_length").to(self.device)
        outputs = self.event_type_model(**inputs)
        logits = torch.sigmoid(outputs.logits).detach().cpu().numpy()[0]
        event_types = [self.ner_args.id2event[i] for i, p in enumerate(logits) if p > 0.5]
        return event_types

    # -------------------------
    # 模块2：触发词抽取
    # -------------------------
    def trigger_predict(self, text, event_type):
        input_ids, attention_mask = self.ner_tokenizer(text)
        outputs = self.trigger_model(input_ids.to(self.device), attention_mask.to(self.device))
        logits = outputs.logits[0][:len(text)]
        labels = [self.ner_id2label[i] for i in logits]
        triggers = get_entities(labels)
        return [(t[0], text[t[1]:t[2] + 1]) for t in triggers]

    # -------------------------
    # 模块3：论元抽取
    # -------------------------
    def re_predict(self, text, event_type, trigger):
        res = []
        event_roles = self.rels[event_type]
        for role in event_roles:
            prompt = event_type + "事件，触发词：" + trigger + "，抽取角色：" + role
            input_ids, attention_mask, token_type_ids = self.re_tokenizer(text, prompt)
            input_ids = input_ids.to(self.device)
            token_type_ids = token_type_ids.to(self.device)
            attention_mask = attention_mask.to(self.device)
            output = self.re_model(input_ids, token_type_ids, attention_mask)
            start_logits = np.argmax(output.start_logits.detach().cpu().numpy(), -1)[0]
            end_logits = np.argmax(output.end_logits.detach().cpu().numpy(), -1)[0]
            ind = 2 + len(prompt)
            attention_mask = attention_mask.detach().cpu().numpy().tolist()[0]
            end_ind = attention_mask.index(0) if 0 in attention_mask else len(attention_mask)
            start_logits = start_logits[ind:end_ind]
            end_logits = end_logits[ind:end_ind]
            i = 0
            j = 0
            while i < len(start_logits) and j < len(end_logits):
                while i < len(start_logits) and start_logits[i] != 1:
                    i += 1
                if i == len(start_logits) or j == len(end_logits):
                    break
                if j == 0:
                    j = i
                for k in range(j, len(end_logits)):
                    if end_logits[k] == 1 and i <= k:
                        res.append((role, text[i:k + 1], i, k))
                        j = k + 1
                        i += k + 1
                        break
                i += 1
        return res

    # -------------------------
    # 事件抽取 pipeline
    # -------------------------
    def predict_pipeline(self, text):
        # 1. 事件类型检测
        event_types = self.event_type_predict(text)

        results = {}
        for et in event_types:
            # 2. 抽取触发词
            triggers = self.trigger_predict(text, et)
            results[et] = []
            for trig in triggers:
                trigger_word = trig[1]
                # 3. 论元抽取
                re_result = self.re_predict(text, et, trigger_word)
                results[et].append({"trigger": trigger_word, "arguments": re_result})
        return results


if __name__ == "__main__":
    data_name = "duee"
    predictor = DueePredictor(data_name)

    with open("./data/duee/ori_data/duee_test2.json", "r") as fp:
        data = fp.read().strip().split("\n")

    for i, d in enumerate(data):
        d = eval(d)
        text = d["text"]
        result = predictor.predict_pipeline(text)
        print("文本>>>>>", text)
        print("抽取结果>>>>>", result)
        print("=" * 100)
        if i > 10:
            break
