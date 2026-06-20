from PIL import Image
from torch import nn
from torchvision import models,transforms
import torch

model=None
class_names=['F_Breakage', 'F_Crushed', 'F_Normal', 'R_Breakage', 'R_Crushed', 'R_Normal']

class DamageClassifierResNet(nn.Module):
    def __init__(self,num_classes=6):
        super().__init__()
        
        self.model = models.resnet50(weights='DEFAULT')

        for param in self.model.parameters():
            param.requires_grad=False
            
        for param in self.model.layer4.parameters():
            param.requires_grad=True
            
        self.model.classifier= nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(self.model.fc.in_features,num_classes))

    def forward(self,x):
        x=self.model(x)
        return x

def predict(image_path):
    image=Image.open(image_path).convert("RGB")
    transform=transforms.Compose([transforms.Resize((224,224)),
        transforms.ToTensor(), 
        transforms.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])
    ])
    transformed_img=transform(image).unsqueeze(0)

    global model

    if model is None:
        model=DamageClassifierResNet()
        model.load_state_dict(torch.load("models/saved_model.pth"))

    model.eval()
    with torch.no_grad():
        outputs=model(transformed_img)
        _,pred=torch.max(outputs,1)
        
    return class_names[pred]
  