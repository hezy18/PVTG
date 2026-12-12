import os
import time
import json
import math
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
import random
import argparse
import re
import pandas as pd

from utils.config import Config
from datasets.ims_dataset import IMSDataset
from datasets.data_prepare import collate_fn
from models.model import MultiScaleTemporalDetrLeaveFocal
from train.trainer import train_one_epoch, evaluate
from train.evaluator import eval_metrics

def set_random_seed(seed=42):
    """固定所有可能影响结果的随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # 多GPU场景
        torch.backends.cudnn.deterministic = True  # 确保CUDA卷积操作确定性
        torch.backends.cudnn.benchmark = False  # 关闭自动优化，保证结果一致

def main(): # args, device, cfg
    parser = argparse.ArgumentParser(description="Training script with dataset selection")
    parser.add_argument("--dataset", type=str, default="ims", choices=["ims", "phd"])
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--is_save_preds", type=int, default=0)
    args = parser.parse_args()

    set_random_seed(args.seed)

    if args.device == 'cuda':
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = "cpu"
    cfg = Config(f"configs/{args.dataset}.yaml")
    
    # here to start
    data_root = cfg.dataset["root"]
    mm_feature_type = cfg.dataset['mm_feature_type'] 
    
    obj_embeddings = np.load(os.path.join(data_root,f'features/{mm_feature_type}_embedding.npy'), allow_pickle=True)
    # T_max = max(obj_embeddings[i].shape[0] for i in range(len(obj_embeddings)))
    T_max = cfg.dataset['T_max']  # 44 P95
    
    # -------- timestamp & log dir --------
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs('results', exist_ok=True)

    log_path = os.path.join(log_dir, f"{timestamp}.log")

    # -------- datasets --------
    if args.dataset == "phd":
        from datasets.phd_dataset import PHDDataset
        OurDataset = PHDDataset
    else:
        OurDataset = IMSDataset
    # train_set = SynPHDDataset(split="train", num_samples=500, user_num = clf['num_users'])
    # val_set   = SynPHDDataset(split="val",   num_samples=100, user_num = clf['num_users'])
    # test_set  = SynPHDDataset(split="test",  num_samples=100, user_num = clf['num_users'])
    train_set = OurDataset(os.path.join(data_root, cfg.dataset["train_path"]), obj_embeddings=obj_embeddings, video2line_path=os.path.join(data_root,f'features/video2save_{mm_feature_type}.json'), T_max=T_max, His_max=cfg.dataset["His_max"])
    val_set   = OurDataset(os.path.join(data_root, cfg.dataset["val_path"]), obj_embeddings=obj_embeddings, video2line_path=os.path.join(data_root,f'features/video2save_{mm_feature_type}.json'), T_max=T_max, His_max=cfg.dataset["His_max"])
    test_set  = OurDataset(os.path.join(data_root, cfg.dataset["test_path"]), obj_embeddings=obj_embeddings, video2line_path=os.path.join(data_root,f'features/video2save_{mm_feature_type}.json'), T_max=T_max, His_max=cfg.dataset["His_max"])

    train_loader = DataLoader(train_set, batch_size=cfg.train["batch_size"], shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_set, batch_size=cfg.train["batch_size"], collate_fn=collate_fn)
    test_loader = DataLoader(test_set, batch_size=cfg.train["batch_size"], collate_fn=collate_fn)

    # -------- model --------
    model = MultiScaleTemporalDetrLeaveFocal(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.train["lr"],  weight_decay=cfg.train["weight_decay"])

    # -------- record buffers --------
    train_losses = []
    val_maps = []
    best_val_map = -math.inf
    checkpoint_path = os.path.join("results", f"{timestamp}_best.pt")

    # -------- open log --------
    with open(log_path, "w") as f:
        f.write("===== Config =====\n")
        f.write(str(cfg)) 
        f.write("\n\n===== Training Log =====\n")

        for epoch in range(cfg.train["epochs"]):
            train_loss = train_one_epoch(model, train_loader, optimizer, cfg, device)

            val_preds, val_labels = evaluate(model, val_loader, device)
            val_map, val_recall, val_nmsd = eval_metrics(val_preds, val_labels)
            val_recall_str = ", ".join([f"R@{k}:{v:.4f}" for k, v in val_recall.items()])
            
            train_losses.append(train_loss)
            val_maps.append(val_map)

            line = (
                f"Epoch {epoch:02d} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val mAP: {val_map:.4f}; recall {val_recall_str}; NMSD: {val_nmsd:.4f}"
            )

            print(line) 
            f.write(line + "\n")
            if math.isfinite(val_map) and val_map > best_val_map:
                best_val_map = val_map
                torch.save({
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "val_map": val_map,
                    "config": cfg._cfg_dict,
                    "seed": args.seed,
                }, checkpoint_path)

        # -------- final test --------
        if best_val_map == -math.inf:
            raise RuntimeError("No finite validation mAP was produced")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model"])
        test_preds, test_labels = evaluate(model, test_loader, device)
        test_map, test_recall, test_nmsd = eval_metrics(test_preds, test_labels)
        test_recall_str = ", ".join([f"R@{k}:{v:.4f}" for k, v in test_recall.items()])
        final_line = f"\nFinal Test mAP: {test_map:.4f}; recall {test_recall_str}; NMSD: {test_nmsd:.4f}"
        print(final_line) 
        f.write(final_line + "\n")
        
        if args.is_save_preds:
            for phrase, dataloader in [('train',train_loader), ('val',val_loader), ('test',test_loader)]:
                evaluate(model, dataloader, device, timestamp, phrase, save=True)

    print(f"\nSaved log to {log_path}")
    return log_path, {'map': test_map, 'recall':test_recall, 'nmsd':test_nmsd}, cfg, args.dataset



def double_y_plot(train_losses, val_maps, fig_path):
    epochs = list(range(len(train_losses)))
    
    fig, ax1 = plt.subplots(figsize=(8, 5))

    color_loss = "tab:blue"
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Train Loss", color=color_loss)
    ax1.plot(epochs, train_losses, color=color_loss, label="Train Loss")
    ax1.tick_params(axis="y", labelcolor=color_loss)
    ax1.grid(True)
    ax1.set_xticks(epochs) 

    ax2 = ax1.twinx()
    color_map = "tab:red"
    ax2.set_ylabel("Val mAP", color=color_map)
    ax2.plot(epochs, val_maps, color=color_map, label="Val mAP")
    ax2.tick_params(axis="y", labelcolor=color_map)
    # ax2.set_ylim(0, 0.2)

    # ---- title ----
    plt.title("Training Curve (Loss & mAP)")

    # ---- combined legend ----
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")

    plt.tight_layout()
    plt.savefig(fig_path)
    plt.close()

def multi_plot(results, fig_path):
    epochs = list(range(len(results["epoch"])))

    # 过滤掉不画的项
    plot_metrics = ['mAP', 'recall@1', 'recall@3', 'NMSD', 'recall@5', 'recall@10']

    fig, axes = plt.subplots(
        nrows=2,
        ncols=3,
        figsize=(10, 6),
        sharex=True
    )

    axes = axes.flatten()

    for ax, metric in zip(axes, plot_metrics):
        val_metric = 'val_'+metric
        values = results[val_metric]

        ax.plot(epochs, values)
        ax.set_title(metric)
        ax.set_xlabel("Epoch")
        ax.set_xticks(epochs)
        ax.grid(True)
        ax.set_ylabel(metric)

    plt.suptitle("Validation Curves", fontsize=14)
    plt.tight_layout() # rect=[0, 0, 1, 0.93]
    plt.savefig(fig_path)
    plt.close()
    

def append_result_to_csv(save_path, log_path, metric, cfg):
    row = {
        "log_path": log_path.split('/')[-1],
        "mAP": metric["map"],
        "Recall@1": metric['recall'][1],
        "Recall@3": metric['recall'][3],
        "Recall@5": metric['recall'][5],
        "Recall@10": metric['recall'][10],
        "NMSD": metric["nmsd"],
        "parameter_dataset": cfg.cfg_to_string('dataset'),
        "parameter_model": cfg.cfg_to_string('model'),
        "parameter_train": cfg.cfg_to_string('train'),
        "parameter_loss": cfg.cfg_to_string('loss')
    }

    df_new = pd.DataFrame([row])

    if os.path.exists(save_path):
        df_old = pd.read_csv(save_path)
        df = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df = df_new

    df.to_csv(save_path, index=False)

def parse_training_log(log_path):
    train_loss = []
    val_map = []
    val_recall = {
        1: [],
        3: [],
        5: [],
        10: []
    }
    val_nmsd = []
    epochs = []

    final_test = {}

    # Epoch 行正则
    epoch_pattern = re.compile(
        r"Epoch\s+(\d+)\s+\|\s+Train Loss:\s+([\d.]+)\s+\|\s+"
        r"Val mAP:\s+([\d.]+);\s+"
        r"recall R@1:([\d.]+),\s+R@3:([\d.]+),\s+R@5:([\d.]+),\s+R@10:([\d.]+);\s+"
        r"NMSD:\s+([\d.]+)"
    )

    # Final test 行正则
    final_pattern = re.compile(
        r"Final Test mAP:\s+([\d.]+);\s+"
        r"recall R@1:([\d.]+),\s+R@3:([\d.]+),\s+R@5:([\d.]+),\s+R@10:([\d.]+);\s+"
        r"NMSD:\s+([\d.]+)"
    )

    with open(log_path, "r") as f:
        for line in f:
            line = line.strip()

            # 解析 epoch 行
            m = epoch_pattern.match(line)
            if m:
                epochs.append(int(m.group(1)))
                train_loss.append(float(m.group(2)))
                val_map.append(float(m.group(3)))
                val_recall[1].append(float(m.group(4)))
                val_recall[3].append(float(m.group(5)))
                val_recall[5].append(float(m.group(6)))
                val_recall[10].append(float(m.group(7)))
                val_nmsd.append(float(m.group(8)))
                continue

            # 解析 final test
            m = final_pattern.match(line)
            if m:
                final_test = {
                    "mAP": float(m.group(1)),
                    "R@1": float(m.group(2)),
                    "R@3": float(m.group(3)),
                    "R@5": float(m.group(4)),
                    "R@10": float(m.group(5)),
                    "NMSD": float(m.group(6)),
                }

    return {
        "epoch": epochs,
        "train_loss": train_loss,
        "val_mAP": val_map,
        "val_recall@1": val_recall[1],
        "val_recall@3": val_recall[3],
        "val_recall@5": val_recall[5],
        "val_recall@10": val_recall[10],
        "val_NMSD": val_nmsd,
        "final_test": final_test
    }

if __name__ == "__main__":
    
    log_path, metrics, cfg, data_name = main()
    save_path = f'results/results_{data_name}.csv'
    append_result_to_csv(save_path, log_path, metrics, cfg)
    # log_path = 'logs/20260105_151019.log'
    # -------- plot --------
    results = parse_training_log(log_path)
    double_y_plot(results['train_loss'], results['val_mAP'], log_path.replace(".log", "_loss.png"))
    multi_plot(results, log_path.replace(".log", "_metrics.png"))
    
