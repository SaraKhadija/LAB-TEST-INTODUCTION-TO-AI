import streamlit as st
import torch
import torchvision.transforms as T
from torchvision import models
from PIL import Image
import requests

labels = requests.get(
    "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
).text.splitlines()

model = models.resnet18(pretrained=True)
model.eval()

transform = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225])
])

st.title("Real-Time Image Classification")

img_file = st.camera_input("Capture Image")

if img_file:
    image = Image.open(img_file)
    st.image(image)

    tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(tensor)
        probs = torch.nn.functional.softmax(output[0], dim=0)

    top5 = torch.topk(probs, 5)

    st.write("Top 5 Predictions:")
    for i in range(5):
        st.write(labels[top5.indices[i]], f"{top5.values[i]*100:.2f}%")
