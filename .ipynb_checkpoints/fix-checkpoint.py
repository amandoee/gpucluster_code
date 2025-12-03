import torch
import yaml
import sys
sys.path.append('./yolov5')  # Ensure yolov5 folder is visible
from models.yolo import Model

# ---------------- SETTINGS ----------------
BROKEN_WEIGHTS = "dataset_final_boxes_yolo/manual_results/A1_Unfrozen_best.pt"
FIXED_WEIGHTS = "fixed_A1_Unfrozen_best.pt"
NC = 2  # Your number of classes
# ------------------------------------------

print(f"🔧 Loading raw weights from {BROKEN_WEIGHTS}...")
state_dict = torch.load(BROKEN_WEIGHTS, map_location="cpu")

# Check if it's already a dict with 'model' (sanity check)
if isinstance(state_dict, dict) and 'model' in state_dict:
    print("⚠️  Wait, this file already has a 'model' key. It might be corrupted or valid.")
    # If this prints, stop and let me know.
    # Otherwise, the script continues assuming it is a raw state_dict.

# Initialize a fresh YOLOv5n skeleton
print("🏗️  Initializing fresh YOLOv5n architecture...")
with open("yolov5/models/yolov5n.yaml") as f:
    cfg = yaml.safe_load(f)
model = Model(cfg, ch=3, nc=NC).to("cpu")

# Attempt to load the weights
print("🔌 Plugging weights into the model...")
try:
    # We try loading. strict=False allows ignoring minor mismatches, 
    # but we check the output to ensure major keys matched.
    results = model.load_state_dict(state_dict, strict=False)
    print(f"   Load Report: {results}")
    
    # If 'missing_keys' is huge (contains all layers), the loading failed completely
    if len(results.missing_keys) > 100:
        print("\n❌ CRITICAL WARNING: It looks like the weights didn't match the architecture.")
        print("   Did you train YOLOv5n? Or was it 5s, 5m, etc.?")
        print("   The script will save, but the model might be empty.")
    else:
        print("✅ Weights matched successfully.")

except Exception as e:
    print(f"❌ Error loading state_dict: {e}")
    sys.exit(1)

# Save in the correct YOLOv5 format
print(f"💾 Saving fixed model to {FIXED_WEIGHTS}...")
ckpt = {'model': model.float()}  # Wrap it in a dictionary
torch.save(ckpt, FIXED_WEIGHTS)

print("\n🎉 DONE! You can now use 'fixed_A1_Unfrozen_best.pt' with torch.hub.")