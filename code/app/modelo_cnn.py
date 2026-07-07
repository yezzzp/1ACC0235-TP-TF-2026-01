import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import efficientnet_v2_s
from PIL import Image

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

ETIQUETAS = {
    'q1': {0: 'Óptimo', 1: 'Rechazado'},
    'q2': {0: 'Intacto', 1: 'Dañado'},
    'q3': {0: 'Tabular', 1: 'Texto Libre'},
}


class ReceiptClassifier(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        backbone = efficientnet_v2_s(weights=None)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.flatten = nn.Flatten()
        self.neck = nn.Sequential(
            nn.Linear(1280, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(dropout)
        )
        self.head_q1 = nn.Linear(512, 2)
        self.head_q2 = nn.Linear(512, 2)
        self.head_q3 = nn.Linear(512, 2)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = self.flatten(x)
        x = self.neck(x)
        return self.head_q1(x), self.head_q2(x), self.head_q3(x)


_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

_model = ReceiptClassifier()
_model.load_state_dict(torch.load('receipt_classifier_cnn.pth', map_location=DEVICE))
_model.to(DEVICE).eval()


def procesar_recibo_cnn(ruta_imagen):
    img = Image.open(ruta_imagen).convert('RGB')
    tensor = _transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        out_q1, out_q2, out_q3 = _model(tensor)

    p1 = F.softmax(out_q1, dim=1)[0]
    p2 = F.softmax(out_q2, dim=1)[0]
    p3 = F.softmax(out_q3, dim=1)[0]

    i1, i2, i3 = p1.argmax().item(), p2.argmax().item(), p3.argmax().item()

    return {
        'q1': {'clase': ETIQUETAS['q1'][i1], 'confianza': round(p1[i1].item()*100, 1)},
        'q2': {'clase': ETIQUETAS['q2'][i2], 'confianza': round(p2[i2].item()*100, 1)},
        'q3': {'clase': ETIQUETAS['q3'][i3], 'confianza': round(p3[i3].item()*100, 1)},
    }