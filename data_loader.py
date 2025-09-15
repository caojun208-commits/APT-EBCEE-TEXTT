import torch
import numpy as np
from torch.utils.data import Dataset, random_split


class NerDataset(Dataset):
    def __init__(self, data, args, tokenizer):
        self.data = data
        self.args = args
        self.tokenizer = tokenizer   # 这里原来写错成 tokenizera
        self.label2id = args.label2id
        self.max_seq_len = args.max_seq_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        # 取出一条数据
        text = self.data[item]["text"]
        labels = self.data[item]["labels"]

        # 截断，保证长度不超过最大序列长度
        if len(text) > self.max_seq_len - 2:
            text = text[:self.max_seq_len - 2]
            labels = labels[:self.max_seq_len - 2]

        # 拼接 [CLS] 和 [SEP]
        tmp_input_ids = self.tokenizer.convert_tokens_to_ids(["[CLS]"] + text + ["[SEP]"])
        attention_mask = [1] * len(tmp_input_ids)

        # padding
        input_ids = tmp_input_ids + [0] * (self.max_seq_len - len(tmp_input_ids))
        attention_mask = attention_mask + [0] * (self.max_seq_len - len(tmp_input_ids))

        # 标签对齐，加上 [CLS] 和 [SEP] 的占位
        labels = [self.label2id[label] for label in labels]
        labels = [0] + labels + [0] + [0] * (self.max_seq_len - len(tmp_input_ids))

        # 转 tensor
        input_ids = torch.tensor(np.array(input_ids))
        attention_mask = torch.tensor(np.array(attention_mask))
        labels = torch.tensor(np.array(labels))

        data = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
        return data


class ReDataset(Dataset):
    # 简单封装关系抽取数据集
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        return self.data[item]


class ReCollate:
    # 用于 DataLoader 的 collate_fn
    def __init__(self, args, tokenizer):
        self.tokenizer = tokenizer
        self.max_seq_len = args.max_seq_len

    def collate(self, batch_data):
        batch_input_ids = []
        batch_attention_mask = []
        batch_token_type_ids = []
        batch_start_labels = []
        batch_end_labels = []

        for d in batch_data:
            text = d["text"]
            start_labels = d["start"]
            end_labels = d["end"]
            prompt = d["prompt"]
            prompt = [i for i in prompt]

            pre_length = 3 + len(prompt)  # [CLS] + prompt + [SEP]
            # 截断
            if len(text) > self.max_seq_len - pre_length:
                text = text[:self.max_seq_len - pre_length]
                start_labels = start_labels[:self.max_seq_len - pre_length]
                end_labels = end_labels[:self.max_seq_len - pre_length]

            # 构造输入序列
            tmp_input_ids = ["[CLS]"] + prompt + ["[SEP]"] + text + ["[SEP]"]
            tmp_input_ids = self.tokenizer.convert_tokens_to_ids(tmp_input_ids)

            attention_mask = [1] * len(tmp_input_ids)
            input_ids = tmp_input_ids + [0] * (self.max_seq_len - len(tmp_input_ids))
            attention_mask = attention_mask + [0] * (self.max_seq_len - len(tmp_input_ids))
            token_type_ids = [0] * self.max_seq_len

            # 标签对齐，加 padding
            start_labels = [-100] * (pre_length - 1) + start_labels + [-100] + [-100] * (
                self.max_seq_len - len(tmp_input_ids))
            end_labels = [-100] * (pre_length - 1) + end_labels + [-100] + [-100] * (
                self.max_seq_len - len(tmp_input_ids))

            # 收集 batch
            batch_input_ids.append(input_ids)
            batch_attention_mask.append(attention_mask)
            batch_token_type_ids.append(token_type_ids)
            batch_start_labels.append(start_labels)
            batch_end_labels.append(end_labels)

        # 转 tensor
        input_ids = torch.tensor(batch_input_ids)
        attention_mask = torch.tensor(batch_attention_mask)
        token_type_ids = torch.tensor(batch_token_type_ids)
        start_labels = torch.tensor(batch_start_labels)
        end_labels = torch.tensor(batch_end_labels)

        data = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
            "start_labels": start_labels,
            "end_labels": end_labels
        }
        return data


def split_dataset(dataset, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42):
    # 数据集划分：训练集/验证集/测试集
    total_size = len(dataset)
    train_size = int(train_ratio * total_size)
    val_size = int(val_ratio * total_size)
    test_size = total_size - train_size - val_size  # 保证三部分相加等于总数

    torch.manual_seed(seed)  # 固定随机种子，保证可复现

    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size]
    )
    return train_dataset, val_dataset, test_dataset
