import time
import numpy as np
import pyautogui
import tkinter as tk


PLAYER_HP_REGION = {"top": 64, "left": 212, "width": 1263, "height": 12}
BOSS_HP_REGION   = {"top": 1157, "left": 626, "width": 1933, "height": 11}

PLAYER_COLOR = np.array([93, 25, 21])   # #5d1915
BOSS_COLOR   = np.array([77, 0, 0])     # #4d0000
TOLERANCE    = 45


def get_region_health(region, ref_color):
    """Return fraction of pixels matching ref_color in [0,1]."""
    img = pyautogui.screenshot(region=(region["left"], region["top"], region["width"], region["height"]))
    arr = np.array(img)[:, :, :3]

    dist = np.linalg.norm(arr.astype(np.int16) - ref_color.astype(np.int16), axis=2)
    mask = dist < TOLERANCE
    return float(mask.mean())

def get_health_quartile(region, ref_color):
    health_frac = get_region_health(region, ref_color)
    if health_frac > 0.75:
        return 4
    elif health_frac > 0.5:
        return 3
    elif health_frac > 0.25:
        return 2
    elif health_frac > 0.0:
        return 1
    else:
        return 0


root = tk.Tk()
root.title("Health Overlay")

# Remove window frame, keep always on top, transparent background
root.overrideredirect(True)
root.attributes("-topmost", True)
root.attributes("-transparentcolor", "black")

canvas = tk.Canvas(root, width=400, height=400, bg="black", highlightthickness=0)
canvas.pack()

player_text = canvas.create_text(200, 200, text="Player HP: --", font=("Consolas", 18, "bold"), fill="lime")
boss_text   = canvas.create_text(200, 240, text="Boss HP: --", font=("Consolas", 18, "bold"), fill="red")


def update():
    player_hp = get_region_health(PLAYER_HP_REGION, PLAYER_COLOR) * 100 * (7/6)
    boss_hp   = get_region_health(BOSS_HP_REGION, BOSS_COLOR) * 100 * (3/2)

    canvas.itemconfig(player_text, text=f"Player HP: {player_hp:.1f}%")
    canvas.itemconfig(boss_text,   text=f"Boss HP:   {boss_hp:.1f}%")

    root.after(200, update)  # update every 200ms


if __name__ == "__main__":
    update()
    root.mainloop()