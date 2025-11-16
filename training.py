import os
import torch
import pandas as pd
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler, random_split
from torchvision import transforms
from PIL import Image
import torch_directml

ACTIONS = [
    "idle",
    "move_forward",
    "move_back",
    "move_left",
    "move_right",
    "roll",
    "jump",
    "attack",
    "heavy_attack",
    "heal",
    "parry"
]
ACTION_TO_IDX = {a: i for i, a in enumerate(ACTIONS)}

SEQ_LEN = 32  # number of frames in a sequence

class EldenSequenceDataset(Dataset):
    def __init__(self, root_dir, transform=None, seq_len=SEQ_LEN):
        self.samples = []
        self.transform = transform
        self.seq_len = seq_len

        for session in os.listdir(root_dir):
            session_path = os.path.join(root_dir, session)
            actions_file = os.path.join(session_path, "labels.csv")

            if not os.path.exists(actions_file):
                continue

            df = pd.read_csv(actions_file)
            frames = df["frame"].tolist()
            actions = df["actions"].tolist()

            for i in range(len(frames) - seq_len):
                seq_frames = frames[i:i+seq_len]
                target_actions = actions[i+seq_len-1]  

                action_vec = torch.zeros(len(ACTIONS))
                for a in target_actions.split("|"):
                    if a in ACTION_TO_IDX:
                        action_vec[ACTION_TO_IDX[a]] = 1

                self.samples.append((session_path, seq_frames, action_vec))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        session_path, seq_frames, action_vec = self.samples[idx]

        imgs = []
        for f in seq_frames:
            img_path = os.path.join(session_path, f)
            img = Image.open(img_path).convert("RGB")
            if self.transform:
                img = self.transform(img)
            imgs.append(img)

        imgs = torch.stack(imgs)  # (T, C, H, W)
        return imgs, action_vec


class SequenceEldenModel(nn.Module):
    def __init__(self, num_actions=len(ACTIONS), hidden_size=256):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2), nn.BatchNorm2d(16), nn.ReLU(),
            nn.Conv2d(16, 32, 5, stride=2), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Flatten()
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 270, 480)
            flatten_size = self.cnn(dummy).shape[1]

        self.temporal = nn.Sequential(
            nn.Conv1d(flatten_size, hidden_size, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(hidden_size, hidden_size, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_size, num_actions)
        )

    def forward(self, x):  # x = (B, T, C, H, W)
        B, T, C, H, W = x.shape
        x = x.view(B*T, C, H, W)
        feats = self.cnn(x)             # (B*T, feat_dim)
        feats = feats.view(B, T, -1)    # (B, T, feat_dim)

        feats = feats.transpose(1, 2)   # (B, feat_dim, T)
        feats = self.temporal(feats)    # (B, hidden_size, T)

        last_feat = feats[:, :, -1]     # (B, hidden_size)

        return self.fc(last_feat)     


device = torch_directml.device()
print("using device:", device)

transform = transforms.Compose([
    transforms.Resize((270, 480)),
    transforms.ToTensor()
])

dataset = EldenSequenceDataset("eldenring_dataset", transform=transform)

val_size = max(1, int(0.1 * len(dataset)))
train_size = len(dataset) - val_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

action_counts = torch.zeros(len(ACTIONS))
for _, _, action_vec in dataset.samples:
    action_counts += action_vec
action_counts[action_counts == 0] = 1
class_weights = 1.0 / action_counts

# Boost roll & parry importance
ROLL_IDX  = ACTION_TO_IDX["roll"]
PARRY_IDX = ACTION_TO_IDX["parry"]
class_weights[ROLL_IDX]  *= 15.0
class_weights[PARRY_IDX] *= 15.0


sample_weights = []
for idx in train_dataset.indices:
    _, _, action_vec = dataset.samples[idx] 
    sample_weight = class_weights[action_vec.bool()].max().item()
    sample_weights.append(sample_weight)


sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

train_loader = DataLoader(train_dataset, batch_size=4, sampler=sampler)
val_loader   = DataLoader(val_dataset, batch_size=4, shuffle=False)

model = SequenceEldenModel().to(device)

loss_weights = torch.ones(len(ACTIONS))
loss_weights[ROLL_IDX]  = 3.0
loss_weights[PARRY_IDX] = 3.0

criterion = nn.BCEWithLogitsLoss(pos_weight=loss_weights.to(device))
optimizer = optim.Adam(model.parameters(), lr=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

best_val_loss = float("inf")
epochs = 10

for epoch in range(epochs):
    model.train()
    total_loss = 0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device).float()

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += loss.item()

    avg_train_loss = total_loss / len(train_loader)

    model.eval()
    val_loss = 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device).float()
            outputs = model(imgs)
            val_loss += criterion(outputs, labels).item()
    avg_val_loss = val_loss / len(val_loader)

    scheduler.step(avg_val_loss)

    print(f"Epoch {epoch+1}/{epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

    # Save best model
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model.state_dict(), "elden_model_seq32_best.pth")
        print(f"Saved new best model (val_loss={best_val_loss:.4f})")

print("Training complete")
