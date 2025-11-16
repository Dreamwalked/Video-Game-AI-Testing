import mss
import cv2
import numpy as np
import time
import os
from pynput import keyboard, mouse

try:
    from health_utils import (
        get_health_quartile,
        PLAYER_HP_REGION,
        PLAYER_COLOR
    )
    print("health_utils loaded")
except Exception as e:
    print(f"Could not import health_utils: {e}")
    get_health_quartile = None


BASE_DIR = "eldenring_dataset_multi_img"
FPS = 30  
FRAME_SIZE = (480, 270)  # width x height
CONTEXT_SIZE = (160, 90)  # downscaled full-frame
FOCUS_SIZE = (224, 224)  # center crop

os.makedirs(BASE_DIR, exist_ok=True)

existing = [d for d in os.listdir(BASE_DIR) if d.startswith("session_")]
if existing:
    nums = [int(d.split("_")[1]) for d in existing if d.split("_")[1].isdigit()]
    next_num = max(nums) + 1 if nums else 1
else:
    next_num = 1

SESSION_DIR = os.path.join(BASE_DIR, f"session_{next_num:03d}")
os.makedirs(SESSION_DIR, exist_ok=True)

print(f"New session folder: {SESSION_DIR}")

pressed_keys = set()
pressed_mouse = set()
recording = False
stop_flag = False

def on_press_key(key):
    global recording, stop_flag
    try:
        if hasattr(key, "char") and key.char is not None:
            k = key.char.lower()
            pressed_keys.add(k)
        else:
            if key == keyboard.Key.space:
                pressed_keys.add("space")
            elif key == keyboard.Key.shift:
                pressed_keys.add("shift")
            elif key == keyboard.Key.ctrl_l:
                pressed_keys.add("ctrl")
            elif key == keyboard.Key.f9:   
                recording = True
                print("Recording started")
            elif key == keyboard.Key.f10:  
                stop_flag = True
                print("Recording stopped")
    except Exception as e:
        print(f"[KeyPress Error] {e}")

def on_release_key(key):
    try:
        if hasattr(key, "char") and key.char is not None:
            pressed_keys.discard(key.char.lower())
        else:
            if key == keyboard.Key.space:
                pressed_keys.discard("space")
            elif key == keyboard.Key.shift:
                pressed_keys.discard("shift")
            elif key == keyboard.Key.ctrl_l:
                pressed_keys.discard("ctrl")
    except Exception as e:
        print(f"[KeyRelease Error] {e}")


def on_click(x, y, button, pressed):
    if pressed:
        pressed_mouse.add(button)
    else:
        pressed_mouse.discard(button)

# Start listeners
key_listener = keyboard.Listener(on_press=on_press_key, on_release=on_release_key)
mouse_listener = mouse.Listener(on_click=on_click)
key_listener.start()
mouse_listener.start()

# Open capture
with mss.mss() as sct:
    monitor = sct.monitors[1]  
    frame_count = 0
    labels = []

    print("Press F9 to start recording, F10 to stop")

    while not stop_flag:
        if recording:
            img = sct.grab(monitor)
            frame = cv2.cvtColor(np.array(img), cv2.COLOR_BGRA2BGR)
            frame = cv2.resize(frame, FRAME_SIZE)

            
            actions = []

            if "w" in pressed_keys: actions.append("move_forward")
            if "a" in pressed_keys: actions.append("move_left")
            if "s" in pressed_keys: actions.append("move_back")
            if "d" in pressed_keys: actions.append("move_right")

            if "space" in pressed_keys: actions.append("roll")
            if "shift" in pressed_keys: actions.append("jump")
            if "r" in pressed_keys: actions.append("heal")
            if "f" in pressed_keys: actions.append("parry")

            if mouse.Button.left in pressed_mouse:
                if "ctrl" in pressed_keys:
                    actions.append("heavy_attack")
                else:
                    actions.append("attack")

            if not actions:
                actions.append("idle")

            fname_base = f"frame_{frame_count:05d}"

            context_img = cv2.resize(frame, CONTEXT_SIZE)
            cv2.imwrite(os.path.join(SESSION_DIR, fname_base + "_context.jpg"), context_img)

            h, w, _ = frame.shape
            ch, cw = FOCUS_SIZE
            center_y, center_x = h // 2, w // 2
            y1, y2 = center_y - ch // 2, center_y + ch // 2
            x1, x2 = center_x - cw // 2, center_x + cw // 2
            crop = frame[max(0,y1):min(h,y2), max(0,x1):min(w,x2)]
            focus_img = cv2.resize(crop, FOCUS_SIZE)
            cv2.imwrite(os.path.join(SESSION_DIR, fname_base + "_focus.jpg"), focus_img)

            player_q = get_health_quartile(PLAYER_HP_REGION, PLAYER_COLOR) if get_health_quartile else -1

            labels.append(f"{fname_base},{'|'.join(actions)},{player_q}\n")

            frame_count += 1
            time.sleep(1/FPS)

if labels:
    labels_file = os.path.join(SESSION_DIR, "labels.csv")
    with open(labels_file, "w") as f:
        f.write("frame,actions,player_hp_quartile\n")
        f.writelines(labels)

    print(f"Saved {frame_count} frames with labels in '{SESSION_DIR}'")
else:
    print("No recording saved.")
