import os, torch, torchvision
from PIL import Image
import torchvision.transforms as T

FOOD101_ROOT = r"C:\Users\eric2\Desktop\CaloriesAI\data\food-101\food-101"
CKPT = r"C:\Users\eric2\Desktop\CaloriesAI\backend\classifiers\weights\resnet18_food101_from_scratch.pth"

# load classes
with open(os.path.join(FOOD101_ROOT,"meta","classes.txt"), "r") as f:
    CLASSES = [ln.strip() for ln in f if ln.strip()]

def load_model():
    model = torchvision.models.resnet18(weights=None, num_classes=len(CLASSES))
    sd = torch.load(CKPT, map_location="cpu")["model"]
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model

def predict(img_path, topk=5):
    tf = T.Compose([
        T.Resize(256), T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    img = Image.open(img_path).convert("RGB")
    x = tf(img).unsqueeze(0)
    with torch.no_grad():
        logits = load_model()(x)
        probs = torch.softmax(logits, dim=1)[0]
    topk_idx = probs.topk(topk).indices.tolist()
    return [(CLASSES[i], float(probs[i])) for i in topk_idx]

if __name__ == "__main__":
    import sys
    print(predict(sys.argv[1] if len(sys.argv)>1 else img_path))
