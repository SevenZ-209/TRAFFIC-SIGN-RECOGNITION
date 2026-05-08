import pandas as pd
import torch
import torch.nn as nn
import numpy as np
import albumentations
import cv2
from tqdm import tqdm
from model import Net

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = Net().to(device)
checkpoint = torch.load('../outputs/sgdmodel.pth', weights_only=False)
model.load_state_dict(checkpoint['model_state_dict'])

criterion = nn.CrossEntropyLoss()

test_df = pd.read_csv('../input/german_traffic_sign/GTSRB/Final_Test/GTSRB_Final_Test_GT/GT-final_test.csv',
                      delimiter=';')
root_dir = '../input/german_traffic_sign/GTSRB/Final_Test/Images/'
aug = albumentations.Compose([albumentations.Resize(48, 48)])

correct = 0
running_loss = 0.0
total = len(test_df)

model.eval()
with torch.no_grad():
    for i in tqdm(range(total)):
        image_path = root_dir + test_df.loc[i, 'Filename']
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) / 255.0
        image = aug(image=np.array(image))['image']
        image = np.transpose(image, (2, 0, 1))
        image = torch.tensor(image, dtype=torch.float).to(device).unsqueeze(0)

        gt_id = int(test_df.loc[i, 'ClassId'])
        target = torch.tensor([gt_id], dtype=torch.long).to(device) 

        outputs = model(image)
        loss = criterion(outputs, target)
        running_loss += loss.item()

        _, preds = torch.max(outputs.data, 1)

        if int(preds) == gt_id:
            correct += 1


test_loss = running_loss / total
test_accuracy = 100.0 * correct / total

print("\n" + "=" * 50)
print(f"TEST LOSS: {test_loss:.4f}")
print(f"TEST ACCURACY: {test_accuracy:.2f}%")
print("=" * 50)