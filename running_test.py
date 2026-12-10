import torch
from PIL import Image
import torchvision.transforms as transforms
from torchvision.models import resnet18
import torch.nn as nn

# 1. Muat arsitektur & bobot terlatih
model = resnet18()
model.fc = nn.Linear(model.fc.in_features, 10)
model.load_state_dict(torch.load("best_resnet18_digit.pth", map_location="cpu"))
model.eval()

# 2. Preprocessing gambar uji (harus sama dengan test_transform saat training)
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 3. Prediksi gambar
img = Image.open("contoh_angka.jpg").convert("RGB")
input_tensor = transform(img).unsqueeze(0)  # Tambah dimensi batch -> [1, 3, 64, 64]

with torch.no_grad():
    output = model(input_tensor)
    probabilities = torch.nn.functional.softmax(output[0], dim=0)
    predicted_class = torch.argmax(probabilities).item()
    confidence = probabilities[predicted_class].item() * 100

print(f"Angka terdeteksi: {predicted_class} (Tingkat keyakinan: {confidence:.2f}%)")