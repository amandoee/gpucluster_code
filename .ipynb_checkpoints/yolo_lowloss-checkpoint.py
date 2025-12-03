import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
import os
import sys
import pandas as pd
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2
import math # Add this at the top if not present

# --- CONFIGURATION ---
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
EPOCHS = 50
BATCH_SIZE = 16
LR = 0.0001
NUM_CLASSES = 2
IMG_SIZE = 640

# Paths
BASE_DIR = 'dataset_final_boxes_yolo'
TRAIN_TXT = os.path.join(BASE_DIR, 'train.txt')
VAL_TXT = os.path.join(BASE_DIR, 'val.txt')

# Import YOLOv5 Utils
sys.path.append('./yolov5')
from utils.loss import ComputeLoss
from utils.autoanchor import check_anchors

# --- 1. ROBUST DATASET ---
class JagerDataset(Dataset):
    def __init__(self, txt_file, transform=None):
        self.transform = transform
        self.img_files = []
        self.labels = [] 
        self.shapes = []
        
        print(f"Loading {os.path.basename(txt_file)}...")
        if not os.path.exists(txt_file):
             raise FileNotFoundError(f"Cannot find {txt_file}")

        with open(txt_file, 'r') as f:
            lines = [x.strip() for x in f.readlines() if x.strip()]
            
        base_dir = os.path.dirname(txt_file)
        
        for line in tqdm(lines):
            # Resolve Path
            if os.path.isabs(line): path = line
            elif line.startswith('dataset_final_boxes_yolo/'): path = line
            else: path = os.path.join(base_dir, line)
            
            self.img_files.append(path)
            
            # Get Label Path
            label_path = self.get_label_path(path)
            
            # Read Shape
            try:
                img = cv2.imread(path)
                if img is not None:
                    h, w = img.shape[:2]
                    self.shapes.append([w, h])
                else:
                    self.shapes.append([640, 640])
            except:
                self.shapes.append([640, 640])

            # Read Labels
            l = []
            if os.path.exists(label_path):
                with open(label_path, 'r') as f:
                    for row in f.readlines():
                        d = list(map(float, row.strip().split()))
                        if len(d) >= 5: l.append(d)
            
            if len(l) > 0: self.labels.append(np.array(l))
            else: self.labels.append(np.zeros((0, 5)))
            
        self.shapes = np.array(self.shapes)

    def get_label_path(self, img_path):
        try:
            if 'images' in img_path:
                label_path = img_path.replace('/images/', '/labels/')
                label_path = os.path.splitext(label_path)[0] + ".txt"
            else:
                label_path = img_path.replace('.jpg', '.txt')
        except:
             label_path = img_path.replace('.jpg', '.txt')
        return label_path

    def __len__(self): return len(self.img_files)

    def __getitem__(self, idx):
        img_path = self.img_files[idx]
        img = cv2.imread(img_path)
        if img is None: return torch.zeros((3,640,640)), torch.zeros((0,6))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        l = self.labels[idx]
        boxes = []
        cls = []
        if len(l) > 0:
            cls = l[:, 0].astype(int).tolist()
            boxes = l[:, 1:].tolist()

        # 1. Try Augmentation
        if self.transform:
            try:
                t = self.transform(image=img, bboxes=boxes, class_labels=cls)
                img = t['image']
                boxes = t['bboxes']
                cls = t['class_labels']
            except: 
                # If augmentation fails, we just ignore it and fall through to step 2
                pass
        
        # 2. MANDATORY RESIZE (The Fix)
        # If 'img' is still a numpy array, it means transform didn't run or failed.
        # We MUST resize it manually to 640x640.
        if isinstance(img, np.ndarray):
            # Resize image
            img = cv2.resize(img, (640, 640))
            
            # Normalize to 0-1 (YOLO expects this)
            img = img.astype(np.float32) / 255.0
            
            # Convert HWC (OpenCV) to CHW (PyTorch)
            img = torch.from_numpy(img).permute(2, 0, 1)
            
            # Note: YOLO labels are relative (0.0-1.0), so we don't need to 
            # change the box coordinates when resizing the whole image!

        n = len(boxes)
        target = torch.zeros((n, 6))
        if n > 0:
            target[:, 1] = torch.tensor(cls)
            target[:, 2:] = torch.tensor(boxes)
            
        return img, target

    @staticmethod
    def collate_fn(batch):
        batch = [b for b in batch if b[0] is not None]
        imgs, targets = zip(*batch)
        for i, t in enumerate(targets): t[:, 0] = i 
        return torch.stack(imgs), torch.cat(targets, 0)

# --- 2. AUGMENTATION ---
def get_train_aug():
    return A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.HorizontalFlip(p=0.5),
        A.Normalize(mean=(0,0,0), std=(1,1,1)), 
        ToTensorV2()
    ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels'], min_visibility=0.1))

def get_val_aug():
    return A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.Normalize(mean=(0,0,0), std=(1,1,1)), 
        ToTensorV2()
    ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels'], min_visibility=0.1))

# --- 3. MAIN TRAINING LOOP ---
def main():
    print(f"--- STARTING SIMPLE TRAINER on {DEVICE} ---")
    
    train_ds = JagerDataset(TRAIN_TXT, transform=get_train_aug())
    val_ds = JagerDataset(VAL_TXT, transform=get_val_aug())
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=JagerDataset.collate_fn, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=JagerDataset.collate_fn, num_workers=2)
    
    print("Loading YOLOv5n from Hub...")
    model = torch.hub.load('ultralytics/yolov5', 'yolov5n', pretrained=True, autoshape=False, verbose=False)
    
    # --- FIX START: Unwrap AutoShape if present ---
    if hasattr(model, 'model') and not isinstance(model.model, nn.Sequential):
        print("Detected AutoShape wrapper. Unwrapping...")
        model = model.model
    # --- FIX END ---
    # Model Surgery: Change Head to 2 Classes
    head = model.model[-1]
    head.nc = NUM_CLASSES

    head.no = NUM_CLASSES + 5
    
    # CRITICAL FIX: Use existing layers to find input channels
    input_channels = [layer.in_channels for layer in head.m]
    
    head.m = nn.ModuleList(
        nn.Conv2d(ch, (NUM_CLASSES + 5) * head.na, 1) for ch in input_channels
    )

    # --- ADD THIS INITIALIZATION BLOCK ---
    print("Initializing Detect Head Biases...")
    for m in head.m:
        b = m.bias.view(head.na, -1)
        # Initialize objectness bias (index 4) to a low value (e.g. -4.5)
        # sigmoid(-4.5) is approx 0.01, meaning 1% chance of object, 99% background.
        b.data[:, 4] = -4.5 
        
        # Optional: Initialize class biases (index 5+) 
        # to uniform probability if you want (usually not strictly necessary for convergence)
        b.data[:, 5:] += math.log(0.6 / (NUM_CLASSES - 0.99))
        
        m.bias = torch.nn.Parameter(b.view(-1), requires_grad=True)
    
    model = model.to(DEVICE)
    
    model.hyp = {
        'lr0': 0.01,  'lrf': 0.01, 'momentum': 0.937, 'weight_decay': 0.0005,
        'warmup_epochs': 3.0, 'warmup_momentum': 0.8, 'warmup_bias_lr': 0.1,
        'box': 0.05, 'cls': 0.5, 'cls_pw': 1.0, 'obj': 1.0, 'obj_pw': 1.0,
        'iou_t': 0.20, 'anchor_t': 4.0, 'fl_gamma': 0.0, 'label_smoothing': 0.0,
        # Augmentation params (kept for completeness)
        'hsv_h': 0.015, 'hsv_s': 0.7, 'hsv_v': 0.4, 'degrees': 0.0,
        'translate': 0.1, 'scale': 0.5, 'shear': 0.0, 'perspective': 0.0,
        'flipud': 0.0, 'fliplr': 0.5, 'mosaic': 1.0, 'mixup': 0.0, 'copy_paste': 0.0
    }
    
    print("Checking Anchors...")
    check_anchors(dataset=train_ds, model=model, thr=4.0, imgsz=IMG_SIZE)
    
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=0.0005)
    compute_loss = ComputeLoss(model)
    
    best_loss = float('inf')
    
    for epoch in range(EPOCHS):
        model.train()
        train_loss_sum = 0
        pbar = tqdm(train_loader, desc=f"Ep {epoch+1}/{EPOCHS}", leave=False)
        
        for imgs, targets in pbar:
            imgs, targets = imgs.to(DEVICE).float(), targets.to(DEVICE)
            
            optimizer.zero_grad()
            preds = model(imgs)
            loss, _ = compute_loss(preds, targets)
            loss.backward()
            optimizer.step()
            
            train_loss_sum += loss.item()
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
            
        avg_train_loss = train_loss_sum / len(train_loader)
        
        model.eval()
        val_loss_sum = 0
        with torch.no_grad():
            for imgs, targets in val_loader:
                imgs, targets = imgs.to(DEVICE).float(), targets.to(DEVICE)
                preds = model(imgs)
                loss, _ = compute_loss(preds[1], targets) 
                val_loss_sum += loss.item()
                
        avg_val_loss = val_loss_sum / len(val_loader)
        
        print(f"Ep {epoch+1}: Train Loss {avg_train_loss:.4f} | Val Loss {avg_val_loss:.4f}")
        
        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            torch.save(model.state_dict(), os.path.join(BASE_DIR, 'best_model_simple.pt'))
            print(f"  --> Saved Best Model (Loss: {best_loss:.4f})")

if __name__ == "__main__":
    main()