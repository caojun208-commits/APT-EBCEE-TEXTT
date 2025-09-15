import os
import json
import torch
import logging
import numpy as np
from datetime import datetime
from tqdm import tqdm
from seqeval.metrics import classification_report
from torch.utils.data import DataLoader
from transformers import AdamW, get_linear_schedule_with_warmup, BertTokenizer

from config import NerConfig
from model import ErnieNer
from data_loader import NerDataset


# ===========================
# Trainer 训练器
# ===========================
class Trainer:
    def __init__(self, output_dir=None, model=None, train_loader=None, dev_loader=None,
                 test_loader=None, optimizer=None, schedule=None, epochs=1, device="cpu",
                 id2label=None, save_step=None):
        self.output_dir = output_dir
        self.model = model
        self.train_loader = train_loader
        self.dev_loader = dev_loader
        self.test_loader = test_loader
        self.epochs = epochs
        self.device = device
        self.optimizer = optimizer
        self.schedule = schedule
        self.id2label = id2label
        self.total_step = len(self.train_loader) * self.epochs  # 总训练步数
        self.save_step = save_step
        self.test_epochs = [5, 10, 13, 15, 20, 25, 30, 35]  # 默认测试 epoch 节点
        self.max_checkpoints = 3  # 最多保留的模型检查点数
        self.logger = logging.getLogger(__name__)
        self.final_report_path = os.path.join(self.output_dir, "final_report.txt")  # 最终报告文件
        self.epoch_losses = []  # 保存每个 epoch 的平均损失
        self.test_epochs = list(range(5, self.epochs + 1, 5))  # 每 5 个 epoch 测试一次

    # ===========================
    # 训练主循环
    # ===========================
    def train(self):
        global_step = 1
        for epoch in range(1, self.epochs + 1):
            epoch_loss = 0.0
            self.model.train()

            # tqdm 显示训练进度
            progress_bar = tqdm(self.train_loader, desc=f"Epoch {epoch}")
            for step, batch_data in enumerate(progress_bar):
                # 数据转移到 GPU/CPU
                batch_data = {k: v.to(self.device) for k, v in batch_data.items()}

                # 前向传播
                outputs = self.model(**batch_data)
                loss = outputs.loss

                # 反向传播 + 参数更新
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                self.schedule.step()

                # 记录损失
                epoch_loss += loss.item()
                global_step += 1
                progress_bar.set_postfix(loss=loss.item())

                # 定期保存模型（按照总步数的 10% 保存一次）
                if global_step % max(1, self.total_step // 10) == 0:
                    self._save_model(f"step_{global_step}.bin")

            # 记录 epoch 平均损失
            avg_loss = epoch_loss / len(self.train_loader)
            self.epoch_losses.append(avg_loss)
            self.logger.info(f"\nEpoch {epoch} 平均训练损失: {avg_loss:.4f}")

            # 每隔 5 个 epoch 测试一次
            if epoch in self.test_epochs:
                self._epoch_test(epoch)

        # 训练结束后保存最终模型
        self._save_model("final_model.bin")
        self._save_training_loss()  # 保存所有损失记录

    # ===========================
    # 单个 epoch 的测试
    # ===========================
    def _epoch_test(self, epoch):
        self.logger.info(f"\n{'=' * 40} 开始Epoch {epoch}测试 {'=' * 40}")
        report = self.test()

        # 将结果写入总报告文件
        with open(self.final_report_path, 'a') as f:
            f.write(f"\n{'=' * 40} Epoch {epoch}测试报告 {'=' * 40}\n")
            f.write(report)

        # 清理临时文件和旧检查点
        self._clean_checkpoints()
        self._clean_temp_reports()

    def _clean_temp_reports(self):
        """清理测试过程中生成的临时报告文件"""
        for f in os.listdir(self.output_dir):
            if f.startswith("epoch") and f.endswith("_result.txt"):
                os.remove(os.path.join(self.output_dir, f))
                self.logger.info(f"已清理临时报告文件：{f}")

    def _save_test_result(self, epoch, report):
        """保存单个 epoch 的测试结果"""
        result_file = os.path.join(self.output_dir, f"epoch{epoch}_result.txt")
        with open(result_file, "w") as f:
            f.write(f"Epoch {epoch} 测试报告 @ {datetime.now()}\n")
            f.write(report)
        self.logger.info(f"测试结果已保存至：{result_file}")

    def _save_training_loss(self):
        """保存训练损失到 CSV 和曲线图"""
        # 保存为 CSV
        csv_path = os.path.join(self.output_dir, "training_losses.csv")
        with open(csv_path, "w") as f:
            f.write("Epoch,Loss\n")
            for i, loss in enumerate(self.epoch_losses, 1):
                f.write(f"{i},{loss:.4f}\n")

        # 绘制损失曲线
        try:
            import matplotlib
            matplotlib.use('Agg')  # 无显示环境下绘图
            import matplotlib.pyplot as plt

            plt.figure(figsize=(10, 6))
            plt.plot(self.epoch_losses, label='Training Loss')
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.title("Training Loss Curve")
            plt.legend()
            plot_path = os.path.join(self.output_dir, "loss_curve.png")
            plt.savefig(plot_path, bbox_inches='tight')
            plt.close()
            self.logger.info(f"损失曲线图已保存至：{plot_path}")
        except ImportError:
            self.logger.warning("未安装matplotlib，跳过生成损失曲线图")
        except Exception as e:
            self.logger.error(f"生成损失曲线时发生异常：{str(e)}")

        self.logger.info(f"训练损失记录已保存至：{csv_path}")

    def _clean_checkpoints(self):
        """自动清理旧的模型检查点，只保留最新 N 个"""
        checkpoints = sorted(
            [f for f in os.listdir(self.output_dir) if f.startswith("epoch")],
            key=lambda x: os.path.getmtime(os.path.join(self.output_dir, x)),
            reverse=True
        )
        for old_file in checkpoints[self.max_checkpoints:]:
            os.remove(os.path.join(self.output_dir, old_file))
            self.logger.info(f"已清理旧检查点：{old_file}")

    def _save_model(self, filename):
        """保存模型权重，并检查磁盘空间"""
        try:
            stat = os.statvfs(self.output_dir)
            free_space = stat.f_bavail * stat.f_frsize

            if free_space < 2 * 1024 ** 3:  # 小于 2GB 提示警告
                self.logger.warning(f"磁盘空间不足！剩余空间：{free_space / 1024 ** 3:.1f}GB")

            save_path = os.path.join(self.output_dir, filename)
            torch.save(self.model.state_dict(), save_path)
            self.logger.info(f"模型已保存至：{save_path}")

        except OSError as e:
            self.logger.error(f"保存失败：{str(e)}")
            if "No space" in str(e):
                self.logger.critical("磁盘空间已耗尽，请清理空间后继续！")
                exit(1)

    # ===========================
    # 测试集评估
    # ===========================
    def test(self):
        self.model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in self.test_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)

                # 获取模型输出
                outputs = self.model(input_ids, attention_mask)
                emissions = outputs.logits  # [batch_size, seq_len, num_labels]

                # CRF 解码得到预测标签
                pred_indexes = self.model.crf.decode(emissions, mask=attention_mask.bool())

                # 预测标签转字符串
                pred_labels = [
                    [self.id2label[idx] for idx in indexes]
                    for indexes in pred_indexes
                ]

                # 真实标签转字符串
                true_indexes = batch['labels'].cpu().numpy()
                true_labels = [
                    [self.id2label[idx] for idx in indexes]
                    for indexes in true_indexes
                ]

                # 去掉 padding 部分
                for i in range(len(true_labels)):
                    seq_len = int(attention_mask[i].sum().item())
                    all_preds.append(pred_labels[i][:seq_len])
                    all_labels.append(true_labels[i][:seq_len])

        # 使用 seqeval 计算 F1/Precision/Recall
        report = classification_report(all_labels, all_preds, digits=4)
        return report


# ===========================
# 日志配置
# ===========================
def setup_logger(output_dir):
    log_dir = os.path.join(output_dir, "training_logs")
    os.makedirs(log_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"training_{timestamp}.log")

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter('%(message)s'))

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return log_file


# ===========================
# 构建优化器 & 学习率调度器
# ===========================
def build_optimizer_and_scheduler(args, model, t_total):
    ernie_params = []
    other_params = []
    for name, param in model.named_parameters():
        if name.startswith('ernie'):
            ernie_params.append(param)
        else:
            other_params.append(param)

    optimizer = AdamW([
        {'params': ernie_params, 'lr': args.ernie_learning_rate},  # ERNIE 层较小学习率
        {'params': other_params, 'lr': args.crf_learning_rate}  # CRF/其他层较大学习率
    ], weight_decay=args.weight_decay)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(args.warmup_proportion * t_total),
        num_training_steps=t_total
    )

    return optimizer, scheduler


# ===========================
# 主入口
# ===========================
def main(data_name):
    # 初始化配置
    args = NerConfig(data_name)
    os.makedirs(args.output_dir, exist_ok=True)

    # 设置日志
    log_file = setup_logger(args.output_dir)
    logging.info(f"训练日志文件已创建：{log_file}")

    # 加载分词器
    tokenizer = BertTokenizer.from_pretrained(args.ernie_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载数据集
    with open(os.path.join(args.data_path, "train.txt")) as f:
        train_data = [json.loads(l) for l in f if l.strip()]
    with open(os.path.join(args.data_path, "dev.txt")) as f:
        dev_data = [json.loads(l) for l in f if l.strip()]

    train_loader = DataLoader(NerDataset(train_data, args, tokenizer),
                              batch_size=args.train_batch_size, shuffle=True)
    test_loader = DataLoader(NerDataset(dev_data, args, tokenizer),
                             batch_size=args.dev_batch_size)

    # 初始化模型
    model = ErnieNer(args).to(device)

    # 优化器 & 调度器
    t_total = len(train_loader) * args.epochs
    optimizer, scheduler = build_optimizer_and_scheduler(args, model, t_total)

    # 初始化训练器
    trainer = Trainer(
        output_dir=args.output_dir,
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        optimizer=optimizer,
        schedule=scheduler,
        epochs=args.epochs,
        device=device,
        id2label=args.id2label,
        save_step=args.save_step
    )

    # 开始训练
    logging.info(f"\n{'=' * 40} 开始训练 {'=' * 40}")
    logging.info(f"总训练步数: {t_total}")
    logging.info(f"批次大小: {args.train_batch_size}")
    logging.info(f"测试节点: {trainer.test_epochs}")
    trainer.train()

    # 最终测试
    logging.info(f"\n{'=' * 40} 最终测试 {'=' * 40}")
    final_report = trainer.test()
    logging.info(f"最终测试结果:\n{final_report}")


if __name__ == "__main__":
    data_name = "duee"
    main(data_name)
