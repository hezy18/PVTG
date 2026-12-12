import os
import json
import pickle
import torch
from torch.utils.data import Dataset
import numpy as np

class IMSDataset(Dataset):
    def __init__(
        self,
        index_path, 
        video2line_path, 
        obj_embeddings, pose_embeddings = None, 
        T_max=100, His_max=40
    ):
        """
        index_path: train.pkl / val.pkl / test.pkl
        obj_embeddings: np.ndarray (clip_embedding.npy loaded once in main)
        video2line_path: video2save_clip_openai.json
        """

        # ---- index ----
        with open(index_path, "rb") as f:
            index = pickle.load(f)

        self.vids = index["vid"]
        self.uids = index["uid"]
        self.hit_idxs = index["hit_idx"]
        self.hit_his = index["hit_shot_history"]
        self.text_embeddings = index["video_text_embedding"]

        # ---- shared embedding ----
        self.obj_embeddings = obj_embeddings
        self.pose_embeddings = pose_embeddings

        # ---- vid -> line_id ----
        with open(video2line_path, "r") as f:
            self.video2line = json.load(f)["videos"]
            
        # ---- max length ----
        self.T_max = T_max
        self.His_max = His_max
        
        # ---- dims ----
        self.obj_dim = obj_embeddings[0].shape[1]
        self.pose_dim = (
            pose_embeddings[0].shape[1] if pose_embeddings is not None else None
        )

    def __len__(self):
        return len(self.vids)

    def __getitem__(self, idx):
        vid = self.vids[idx]
        uid = self.uids[idx]
        hit_idx = self.hit_idxs[idx]
        hit_his = self.hit_his[idx]
        text_embedding = np.asarray(self.text_embeddings[idx], dtype=np.float32)
        if text_embedding.ndim != 1:
            raise ValueError("video_text_embedding must be a one-dimensional vector per sample")

        # =====================================================
        # Target video
        # =====================================================
        target_line_id = self.video2line[str(vid)]["line_id"]
        tgt_obj_raw = self.obj_embeddings[target_line_id]    # [T_i, D]
        tgt_pose_raw = (
            self.pose_embeddings[target_line_id]
            if self.pose_embeddings is not None
            else None
        )

        T_i = min(tgt_obj_raw.shape[0], self.T_max)

        tgt_obj = np.zeros((self.T_max, self.obj_dim), dtype=np.float32)
        tgt_obj[:T_i] = tgt_obj_raw[:T_i]

        if tgt_pose_raw is not None:
            tgt_pose = np.zeros((self.T_max, self.pose_dim), dtype=np.float32)
            tgt_pose[:T_i] = tgt_pose_raw[:T_i]
        else:
            tgt_pose = None
        
        tgt_mask = np.zeros(self.T_max, dtype=bool)
        tgt_mask[:T_i] = True
        
        # ---- labels ----
        label = np.zeros(self.T_max, dtype=np.float32)
        for t in hit_idx:
            if 0 <= t < T_i:
                label[t] = 1.0
        
        # =====================================================
        # Preference history
        # =====================================================
        pref_obj = np.zeros((self.His_max, self.obj_dim), dtype=np.float32)
        pref_pose = (
            np.zeros((self.His_max, self.pose_dim), dtype=np.float32)
            if self.pose_embeddings is not None
            else None
        )
        his_mask = np.zeros(self.His_max, dtype=bool)

        h_cnt = 0
        for his in hit_his:
            for his_vid, his_hit_idx in his.items():
                    
                if h_cnt >= self.His_max:
                    break
                
                his_line_id = self.video2line[str(his_vid)]["line_id"]
                his_obj_emb = self.obj_embeddings[his_line_id]
                if pref_pose is not None:
                    his_pose_emb = self.pose_embeddings[his_line_id]

                for his_hit in his_hit_idx:
                    if his_hit < 0 or his_hit >= his_obj_emb.shape[0]:
                        continue

                    pref_obj[h_cnt] = his_obj_emb[his_hit]

                    if pref_pose is not None:
                        pref_pose[h_cnt] = his_pose_emb[his_hit]

                    his_mask[h_cnt] = True
                    h_cnt += 1
                    if h_cnt >= self.His_max:
                        break

            if h_cnt >= self.His_max:
                break
        
        # import pdb; pdb.set_trace()
        return {
            # "vid": torch.tensor(vid, dtype=torch.long),
            "user_his_embedding": torch.tensor(pref_obj, dtype=torch.float), # (40, 768)
            "item_embedding": torch.tensor(tgt_obj, dtype=torch.float), # (44, 768)
            "user_mask": torch.from_numpy(his_mask),
            "item_mask": torch.from_numpy(tgt_mask), 
            "user_id": torch.tensor(uid, dtype=torch.long),
            "item_id": torch.tensor(vid, dtype=torch.long),
            "video_text_embedding": torch.from_numpy(text_embedding),
            "label": torch.from_numpy(label).float(),
        }

