import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import ImageGrab
import pydirectinput
import win32gui
import time
from collections import deque
import torch_directml

import torch
import torch.nn as nn

class EldenSequenceModel(nn.Module):
    def __init__(self, num_actions, seq_len=32, hidden_size=256):
        super().__init__()
        self.seq_len = seq_len
        
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2), nn.ReLU(),
            nn.Conv2d(16, 32, 5, stride=2), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2), nn.ReLU(),
            nn.Flatten()
        )
        
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 270, 480)
            self.flatten_size = self.cnn(dummy).shape[1]
        
        self.temporal = nn.Sequential(
            nn.Conv1d(self.flatten_size, hidden_size, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(hidden_size, hidden_size, kernel_size=3, padding=1),
            nn.ReLU()
        )
        
        self.fc = nn.Linear(hidden_size, num_actions)
    
    def forward(self, x):
        # x: [batch, seq, 3, H, W]
        b, s, c, h, w = x.shape
        x = x.view(b * s, c, h, w)
        
        feats = self.cnn(x)              # [B*T, feat_dim]
        feats = feats.view(b, s, -1)     # [B, T, feat_dim]
        
        feats = feats.transpose(1, 2)    # [B, feat_dim, T]
        feats = self.temporal(feats)     # [B, hidden_size, T]
        
        last_feat = feats[:, :, -1]      # [B, hidden_size]
        return self.fc(last_feat)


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

ACTION_KEYS = {
    "move_forward": "w",
    "move_back": "s",
    "move_left": "a", 
    "move_right": "d",
    "jump": "shift",
    "roll": "space",
    "attack": "mouse_left",
    "heavy_attack": "ctrl_mouse_left",
    "heal": "k",  
    "idle": None,
    "parry": "f"
}


#device = torch.device("cpu")  # switch to torch_directml.device() if using DirectML
device = torch_directml.device()
model = EldenSequenceModel(num_actions=len(ACTIONS)).to(device)
model.load_state_dict(torch.load("elden_model_seq32.pth", map_location=device), strict=False)
model.eval()

# === SCREEN TRANSFORM ===
transform = T.Compose([
    T.Resize((270, 480)),
    T.ToTensor()
])

SEQ_LEN = 32
frame_buffer = deque(maxlen=SEQ_LEN)

def get_game_window(title_part="ELDEN RING"):
    def enum_callback(hwnd, result):
        if title_part in win32gui.GetWindowText(hwnd):
            result.append(hwnd)
    hwnds = []
    win32gui.EnumWindows(enum_callback, hwnds)
    return hwnds[0] if hwnds else None

currently_pressed = set()

def press_actions(action_indices):
    global currently_pressed
    actions_pressed = [ACTIONS[i] for i in action_indices]

    # If roll is pressed but no movement, add 'move_forward'
    movement_keys = {"move_forward", "move_back", "move_left", "move_right"}
    if "roll" in actions_pressed and not any(k in actions_pressed for k in movement_keys):
        actions_pressed.append("move_forward")

    desired_movement = set(k for k in actions_pressed if k in movement_keys)
    for key in desired_movement - currently_pressed:
        pydirectinput.keyDown(ACTION_KEYS[key])
    for key in currently_pressed - desired_movement:
        pydirectinput.keyUp(ACTION_KEYS[key])
    currently_pressed = desired_movement

    if "parry" in actions_pressed:
        pydirectinput.keyDown(ACTION_KEYS["parry"])
        time.sleep(0.05)
        pydirectinput.keyUp(ACTION_KEYS["parry"])
    else:
        for action in actions_pressed:
            if action in movement_keys:
                continue
            key = ACTION_KEYS[action]
            if key == "mouse_left":
                pydirectinput.click()
            elif key == "ctrl_mouse_left":
                pydirectinput.keyDown("ctrl")
                pydirectinput.click()
                pydirectinput.keyUp("ctrl")
            elif key is not None:
                pydirectinput.keyDown(key)
                time.sleep(0.05)
                pydirectinput.keyUp(key)

    if actions_pressed:
        print("Actions pressed:", actions_pressed)


hwnd = get_game_window("ELDEN RING")
if hwnd is None:
    print("Game window not found!")
    exit()

print("Starting live play...")

while True:
    bbox = win32gui.GetWindowRect(hwnd)
    img = ImageGrab.grab(bbox)
    img = transform(img)

    frame_buffer.append(img)

    if len(frame_buffer) == SEQ_LEN:
        seq = torch.stack(list(frame_buffer)).unsqueeze(0).to(device)  # [1, seq, 3, H, W]

        with torch.no_grad():
            outputs = model(seq)
            probs = torch.sigmoid(outputs).squeeze()
    
            topk = 1
            _, top_indices = torch.topk(probs, topk)
            action_indices = top_indices.tolist()

        press_actions(action_indices)

    time.sleep(0.1)
