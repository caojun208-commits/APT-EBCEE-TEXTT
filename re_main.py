import os
import json
import torch
import numpy as np

from config import ReConfig
from model import BertRe
from data_loader import ReDataset, ReCollate

from tqdm import tqdm
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader
from transformers import AdamW, get_linear_schedule_with_warmup, BertTokenizer


class Trainer:
    def __init__(self,
                 output_dir=None,
                 model=None,
                 train_loader=None,
                 dev_loader=None,
                 test_loader=None,
                 optimizer=None,
                 schedule=None,
                 epochs=1,
                 device="cpu",
                 save_step=None, ):
        """
        RE任务训练器
        Args:
            output_dir: 模型和日志的输出目录
            model: 关系抽取模型
            train_loader/dev_loader/test_loader: 数据加载器
            optimizer: 优化器
            schedule: 学习率调度器
            epochs: 训练轮数
            device: 训练设备 (cpu / cuda)
            save_step: 每多少步保存一次模型
        """
        self.output_dir = output_dir
        self.model = model
        self.train_loader = train_loader
        self.dev_loader = dev_loader
        self.test_loader = test_loader
        self.epochs = epochs
        self.device = device
        self.optimizer = optimizer
        self.schedule = schedule
        self.total_step = len(self.train_loader) * self.epochs
        self.save_step = save_step

    def train(self):
        """训练主循环"""
        global_step = 1
        for epoch in range(1, self.epochs + 1):
            for step, batch_data in enumerate(self.train_loader):
                self.model.train()
                # 将数据转移到 GPU/CPU
                for key, value in batch_data.items():
                    batch_data[key] = value.to(self.device)

                input_ids = batch_data["input_ids"]
                attention_mask = batch_data["attention_mask"]
                token_type_ids = batch_data["token_type_ids"]
                start_labels = batch_data["start_labels"]
                end_labels = batch_data["end_labels"]

                # 前向传播，计算损失
                output = self.model(input_ids, attention_mask, token_type_ids, start_labels, end_labels)
                loss = output.loss

                # 反向传播
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                self.schedule.step()

                print(f"【train】{epoch}/{self.epochs} {global_step}/{self.total_step} loss:{loss.item()}")
                global_step += 1

                # 定期保存模型
                if global_step % self.save_step == 0:
                    torch.save(self.model.state_dict(), os.path.join(self.output_dir, "pytorch_model_re.bin"))

        # 保存最终模型
        torch.save(self.model.state_dict(), os.path.join(self.output_dir, "pytorch_model_re.bin"))

    def decode(self, start, end, start_inds, end_inds):
        """
        解码函数：根据start/end标签解码预测结果
        Args:
            start, end: 模型预测的start/end标签
            start_inds, end_inds: 掩码，标记有效位置
        Returns:
            res: 实体区间列表
        """
        res = []
        for st, en, start_ind, end_ind in zip(start, end, start_inds, end_inds):
            start = start_ind.index(1)
            end = end_ind.index(0) if 0 in end_ind else len(end_ind)
            flag = False
            st = st[start:end]
            en = en[start:end]
            i = 0
            j = 0
            tmp = []  # 存储多个答案
            while i < len(st) and j < len(en):
                while i < len(st) and st[i] != 1:
                    i += 1
                if i == len(st) or j == len(en):
                    break
                if j == 0:
                    j = i
                for k in range(j, len(en)):
                    if en[k] == 1:
                        if i <= k:
                            tmp.append((i, k))
                        j = k + 1
                        i += k + 1
                        flag = True
                        break
                i += 1
            if len(tmp) != 0:
                res.append(tmp)
            if not flag:
                res.append(["未识别"])
        return res

    def test(self):
        """模型测试"""
        # 加载训练好的模型
        self.model.load_state_dict(torch.load(os.path.join(self.output_dir, "pytorch_model_re.bin")))
        self.model.eval()

        total_num = 0
        correct_num = 0

        for step, batch_data in enumerate(tqdm(self.test_loader)):
            for key, value in batch_data.items():
                batch_data[key] = value.to(self.device)

            input_ids = batch_data["input_ids"]
            attention_mask = batch_data["attention_mask"]
            token_type_ids = batch_data["token_type_ids"]
            start_labels = batch_data["start_labels"]
            end_labels = batch_data["end_labels"]

            # 前向传播
            output = self.model(input_ids, attention_mask, token_type_ids, start_labels, end_labels)

            # 取 start/end logits
            start_logits = np.argmax(output.start_logits.detach().cpu().numpy(), -1).tolist()
            end_logits = np.argmax(output.end_logits.detach().cpu().numpy(), -1).tolist()

            start_labels = output.start_labels.detach().cpu().numpy()
            end_labels = output.end_labels.detach().cpu().numpy()

            # 有效位置标记
            start_inds = np.where(start_labels != -100, 1, 0).tolist()
            end_inds = attention_mask.detach().cpu().numpy().tolist()

            start_labels = start_labels.tolist()
            end_labels = end_labels.tolist()

            # 解码预测与真实值
            pred = self.decode(start_logits, end_logits, start_inds, end_inds)
            true = self.decode(start_labels, end_labels, start_inds, end_inds)

            print(pred)
            print(true)
            print("=" * 100)
            assert len(pred) == len(true)

            # 统计正确率
            correct_num += sum([1 if pred[i] == true[i] else 0 for i in range(len(true))])
            total_num += len(true)

        result = {
            'total': total_num,
            "correct": correct_num,
            "accuracy": correct_num / total_num
        }

        return result


def build_optimizer_and_scheduler(args, model, t_total):
    """构建优化器和学习率调度器，支持差分学习率"""
    module = model.module if hasattr(model, "module") else model

    no_decay = ["bias", "LayerNorm.weight"]
    model_param = list(module.named_parameters())

    bert_param_optimizer = []
    other_param_optimizer = []

    for name, para in model_param:
        space = name.split('.')
        if space[0] == 'bert_module' or space[0] == "bert":
            bert_param_optimizer.append((name, para))
        else:
            other_param_optimizer.append((name, para))

    optimizer_grouped_parameters = [
        # bert 参数
        {"params": [p for n, p in bert_param_optimizer if not any(nd in n for nd in no_decay)],
         "weight_decay": args.weight_decay, 'lr': args.learning_rate},
        {"params": [p for n, p in bert_param_optimizer if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0, 'lr': args.learning_rate},

        # 其他模块，差分学习率
        {"params": [p for n, p in other_param_optimizer if not any(nd in n for nd in no_decay)],
         "weight_decay": args.weight_decay, 'lr': args.learning_rate},
        {"params": [p for n, p in other_param_optimizer if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0, 'lr': args.learning_rate},
    ]

    optimizer = AdamW(optimizer_grouped_parameters, lr=args.learning_rate, eps=args.adam_epsilon)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(args.warmup_proportion * t_total), num_training_steps=t_total
    )

    return optimizer, scheduler


def main(data_name):
    """主函数：加载数据，训练并测试"""
    args = ReConfig(data_name)

    # 保存参数配置
    with open(os.path.join(args.output_dir, "re_args.json"), "w") as fp:
        json.dump(vars(args), fp, ensure_ascii=False, indent=2)

    tokenizer = BertTokenizer.from_pretrained(args.bert_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载数据
    with open(os.path.join(args.data_path, "train.txt"), "r") as fp:
        train_data = fp.read().split("\n")
    train_data = [json.loads(d) for d in train_data]

    with open(os.path.join(args.data_path, "dev.txt"), "r") as fp:
        dev_data = fp.read().split("\n")
    dev_data = [json.loads(d) for d in dev_data]

    re_collate = ReCollate(args, tokenizer)
    train_dataset = ReDataset(train_data)
    dev_dataset = ReDataset(dev_data)

    # 构建 DataLoader
    train_loader = DataLoader(train_dataset, shuffle=True, batch_size=args.train_batch_size, num_workers=2,
                              collate_fn=re_collate.collate)
    dev_loader = DataLoader(dev_dataset, shuffle=False, batch_size=args.dev_batch_size, num_workers=2,
                            collate_fn=re_collate.collate)

    # 初始化模型
    model = BertRe(args)
    model.to(device)

    t_total = len(train_loader) * args.epochs
    optimizer, schedule = build_optimizer_and_scheduler(args, model, t_total)

    # 初始化训练器
    train = Trainer(
        output_dir=args.output_dir,
        model=model,
        train_loader=train_loader,
        dev_loader=dev_loader,
        test_loader=dev_loader,
        optimizer=optimizer,
        schedule=schedule,
        epochs=args.epochs,
        device=device,
        save_step=args.save_step,
    )

    # 训练
    train.train()

    # 测试
    result = train.test()
    print("总共：{}，正确：{}，准确率：{}".format(result["total"], result["correct"], result["accuracy"]))


if __name__ == "__main__":
    data_name = "duee"
    main(data_name)
