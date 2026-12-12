import json
from collections import defaultdict
from pathlib import Path

import torch
from tqdm import tqdm

from losses.total_loss import total_loss


def save_preds_json(save_path, preds, labels, user_ids, video_ids):
    if not (len(preds) == len(user_ids) == len(video_ids)):
        raise ValueError("preds, user_ids, and video_ids must have equal lengths")
    result = defaultdict(dict)
    for uid, vid, pred in zip(user_ids, video_ids, preds):
        result[int(uid)][int(vid)] = torch.as_tensor(pred).detach().cpu().tolist()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with save_path.open("w") as f:
        json.dump(result, f, indent=2)


def _forward_batch(model, batch, device):
    return model(
        usr_id=batch["user_id"].to(device),
        usr_feat=batch["user_his_embedding"].to(device),
        usr_mask=batch["user_mask"].to(device),
        vid_id=batch["item_id"].to(device),
        vid_feat=batch["item_embedding"].to(device),
        vid_mask=batch["item_mask"].to(device),
        vid_text_feat=batch["video_text_embedding"].to(device),
    )


@torch.no_grad()
def evaluate(model, loader, device=None, time_stamp="", phrase="", save=False):
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    preds, labels, uids, vids = [], [], [], []
    for batch in tqdm(loader, leave=False):
        pred = _forward_batch(model, batch, device)
        masks = batch["item_mask"].to(device).bool()
        label = batch.get("label")
        if label is None and not save:
            raise ValueError("label is required to evaluate metrics")
        if label is not None:
            label = label.to(device)
        for i in range(pred.size(0)):
            preds.append(pred[i, masks[i]].detach().cpu())
            labels.append(None if label is None else label[i, masks[i]].detach().cpu())
            uids.append(batch["user_id"][i].detach().cpu())
            vids.append(batch["item_id"][i].detach().cpu())
    if save:
        save_preds_json(f"results/{time_stamp}_{phrase}.json", preds, labels, uids, vids)
    else:
        return preds, labels


def train_one_epoch(model, loader, optimizer, cfg, device):
    model.train()
    loss_sum = 0.0
    num_frames = 0
    for batch in tqdm(loader, leave=False):
        mask = batch["item_mask"].to(device).bool()
        valid_count = int(mask.sum().item())
        if valid_count == 0:
            continue
        pred = _forward_batch(model, batch, device)
        loss = total_loss(pred, batch["label"].to(device), mask=mask, cfg=cfg)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * valid_count
        num_frames += valid_count
    return loss_sum / max(num_frames, 1)
