# model.py
import torch
import torch.nn as nn
from torchcrf import CRF
from transformers import AutoModel, AutoConfig


# 模型输出封装类，用来统一 NER 和 RE 的输出格式
class ModelOutput:
    def __init__(self,
                 logits=None,
                 labels=None,
                 loss=None,
                 start_logits=None,
                 end_logits=None,
                 start_labels=None,
                 end_labels=None):
        self.logits = logits  # NER 的预测结果
        self.labels = labels  # NER 的真实标签
        self.loss = loss  # 损失值
        self.start_logits = start_logits  # RE 起始位置预测结果
        self.end_logits = end_logits  # RE 结束位置预测结果
        self.start_labels = start_labels  # RE 起始位置真实标签
        self.end_labels = end_labels  # RE 结束位置真实标签


# 命名实体识别模型：ERNIE + BiLSTM + CRF
class ErnieNer(nn.Module):
    def __init__(self, args):
        super(ErnieNer, self).__init__()
        # 加载预训练 ERNIE
        self.ernie = AutoModel.from_pretrained(args.ernie_dir)
        self.ernie_config = AutoConfig.from_pretrained(args.ernie_dir)
        hidden_size = self.ernie_config.hidden_size

        # BiLSTM 层（提取序列特征）
        self.lstm_hidden = 128
        self.bilstm = nn.LSTM(hidden_size, self.lstm_hidden, num_layers=1, bidirectional=True,
                              batch_first=True, dropout=0.25, proj_size=0)
        # 全连接层，将 BiLSTM 输出映射到标签空间
        self.linear = nn.Linear(self.lstm_hidden * 2, args.num_labels)
        # CRF 层，用于序列标注
        self.crf = CRF(args.num_labels, batch_first=True)

    def forward(self, input_ids, attention_mask, labels=None):
        # 1. 经过 ERNIE 编码
        outputs = self.ernie(input_ids=input_ids, attention_mask=attention_mask)
        seq_out = outputs.last_hidden_state
        # 2. 经过 BiLSTM
        seq_out, _ = self.bilstm(seq_out)
        # 3. 线性层映射
        emissions = self.linear(seq_out)

        loss = None
        if labels is not None:
            # CRF 计算损失（负对数似然）
            loss = -self.crf(emissions, labels, mask=attention_mask.bool(), reduction='mean')

        # 返回封装的输出
        return ModelOutput(logits=emissions, labels=labels, loss=loss)


# 关系抽取模型：ERNIE + 起始/结束位置分类
class ErnieRe(nn.Module):
    def __init__(self, args):
        super(ErnieRe, self).__init__()
        # ⚠️ 这里 num_labels 没有定义，最好改为 args.num_labels
        self.ernie = AutoModelForTokenClassification.from_pretrained(args.ernie_dir, num_labels=args.num_labels)
        self.ernie_config = ErnieConfig.from_pretrained(args.ernie_dir)  # 加载 ERNIE 配置
        self.hidden_size = self.ernie_config.hidden_size

        # 起始位置分类器（2 类：开始/非开始）
        self.start_linear = nn.Linear(self.hidden_size, 2)
        # 结束位置分类器（2 类：结束/非结束）
        self.end_linear = nn.Linear(self.hidden_size, 2)

        # 交叉熵损失
        self.criterion = nn.CrossEntropyLoss()

    def forward(self,
                input_ids,
                attention_mask,
                token_type_ids,
                start_labels=None,
                end_labels=None):
        # 1. 经过 ERNIE 编码
        ernie_output = self.ernie(input_ids=input_ids)
        seq_out = ernie_output[0]  # [batch_size, max_seq_len, hidden_size]

        # 2. 预测起始和结束位置
        start_logits = self.start_linear(seq_out)
        end_logits = self.end_linear(seq_out)

        loss = None
        if start_labels is not None:
            # 展平计算交叉熵
            start_ = start_logits.view(-1, 2)
            start_labels_ = start_labels.view(-1)
            end_ = end_logits.view(-1, 2)
            end_labels_ = end_labels.view(-1)

            # 起始和结束位置的损失
            start_loss = self.criterion(start_, start_labels_)
            end_loss = self.criterion(end_, end_labels_)
            loss = start_loss + end_loss

        # 封装输出
        model_output = ModelOutput(start_logits=start_logits,
                                   end_logits=end_logits,
                                   start_labels=start_labels,
                                   end_labels=end_labels,
                                   loss=loss)
        return model_output
