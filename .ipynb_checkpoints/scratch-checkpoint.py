import torch
import torch.optim as optim
# Import DataLoader and transforms as before
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import os
import sys
from PIL import Image

# 1. Setup the YOLOv5 path if needed
sys.path.insert(0, '/home/dl01e25/yolov5') 
from models.yolo import Model
from utils.loss import ComputeLoss
# 🌟 CHANGE 1: Assuming collate_fn is available alongside LoadImagesAndLabels
from utils.dataloaders import LoadImagesAndLabels 


# 2. Device Setup
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# 3. Model Loading and Device Assignment
model = torch.hub.load('ultralytics/yolov5', 'yolov5n', pretrained=True, classes=2)
model.to(device)


# 4. Hyperparameters
model.hyp = {
        'lr0': 0.01,  'lrf': 0.01, 'momentum': 0.937, 'weight_decay': 0.0005,
        'warmup_epochs': 3.0, 'warmup_momentum': 0.8, 'warmup_bias_lr': 0.1,
        'box': 0.05, 'cls': 0.5, 'cls_pw': 1.0, 'obj': 1.0, 'obj_pw': 1.0,
        'iou_t': 0.20, 'anchor_t': 4.0, 'fl_gamma': 0.0, 'label_smoothing': 0.0,
        'hsv_h': 0.015, 'hsv_s': 0.7, 'hsv_v': 0.4, 'degrees': 0.0,
        'translate': 0.1, 'scale': 0.5, 'shear': 0.0, 'perspective': 0.0,
        'flipud': 0.0, 'fliplr': 0.5, 'mosaic': 1.0, 'mixup': 0.0, 'copy_paste': 0.0
    }

# 5. Loss Function Instantiation
compute_loss = ComputeLoss(model)


# 6. Data Loader Setup (Now correctly wrapped)
train_path = 'dataset_final_boxes_yolo/images/'

# 6a. Create the Dataset instance
dataset = LoadImagesAndLabels(
    path=train_path, 
    img_size=640, 
    batch_size=8, # Used internally for buffer/mosaic
    augment=True,
    hyp=model.hyp, 
    rect=False, 
    stride=32,
    single_cls=False, 
)

# 6b. 🌟 CHANGE 2: Wrap the Dataset in a DataLoader with batch_size=8 and custom collate_fn
dataloader = DataLoader(
    dataset,
    batch_size=8,  # ACTUAL BATCH SIZE
    shuffle=True,  # Good practice for training
    num_workers=4, # Use multiple workers for faster loading (optional, but recommended)
    collate_fn=LoadImagesAndLabels.collate_fn, # Use the YOLOv5 custom collate function for variable-length targets
    #collate_fn=LoadImagesAndLabels.collate_fn
)


# 7. Optimizer Definition
optimizer = optim.Adam(model.parameters(), lr=0.001)
num_epochs=50
#model.save("./gpu_test.pt")
# 8. Training Loop
print(f"Starting training for {num_epochs} epochs with Batch Size 16...")

for epoch in range(num_epochs):
    model.train()
    
    # The batch size is now 8, and the data is 4D (B, C, H, W)
    for i, (images, targets, paths, shapes) in enumerate(dataloader):
        
        # 8a. Move data to the same device as the model (cuda:0)
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        
        # 8b. FIX: Convert ByteTensor (0-255) to FloatTensor (0.0-1.0)
        images = images.float() / 255.0 

        # The DataLoader is now providing batched (4D) input.
        
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(images)
        
        # Calculate loss
        loss, _ = compute_loss(outputs, targets)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        avg_loss = loss.item() / len(dataloader)
        print(f"Epoch [{epoch+1}/{num_epochs}], Batch [{i}/{len(dataloader)}], Loss: {avg_loss:.4f}")

torch.save(model,"model_test.pt")
