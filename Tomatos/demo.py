import cv2
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
from ultralytics import YOLO
import numpy as np

model = YOLO("best_yolo_tomato.pt")

CLASS_NAMES = ["Grade A", "Grade B", "Grade C"]

COLORS = {
    "Grade A": "#2ecc71",
    "Grade B": "#f39c12",
    "Grade C": "#e74c3c"
}

DESCRIPTIONS = {
    "Grade A": "Premium quality — healthy tomato",
    "Grade B": "Secondary quality — deformed tomato",
    "Grade C": "Diseased or pest-damaged tomato"
}

BG       = "#0f0f0f"
CARD     = "#1a1a1a"
ACCENT   = "#e74c3c"
TEXT     = "#ffffff"
SUBTEXT  = "#888888"

app = tk.Tk()
app.title("Tomato Grading System")
app.geometry("900x650")
app.configure(bg=BG)
app.resizable(False, False)

header = tk.Frame(app, bg=BG)
header.pack(fill="x", padx=30, pady=(25, 0))

tk.Label(header, text="TOMATO", font=("Helvetica", 28, "bold"),
         bg=BG, fg=ACCENT).pack(side="left")
tk.Label(header, text=" GRADING SYSTEM", font=("Helvetica", 28, "bold"),
         bg=BG, fg=TEXT).pack(side="left")
tk.Label(header, text="YOLOv8s-cls  |  Grade A / B / C",
         font=("Helvetica", 10), bg=BG, fg=SUBTEXT).pack(side="right", pady=10)

tk.Frame(app, bg=ACCENT, height=2).pack(fill="x", padx=30, pady=(10, 20))

main = tk.Frame(app, bg=BG)
main.pack(fill="both", expand=True, padx=30)

left = tk.Frame(main, bg=CARD, width=420, height=420,
                highlightbackground="#2a2a2a", highlightthickness=1)
left.pack(side="left", fill="both", expand=True)
left.pack_propagate(False)

img_placeholder = tk.Label(left, text="No image selected\n\nClick 'Select Image' to begin",
                            font=("Helvetica", 12), bg=CARD, fg=SUBTEXT,
                            justify="center")
img_placeholder.pack(expand=True)

image_label = tk.Label(left, bg=CARD)

right = tk.Frame(main, bg=BG, width=380)
right.pack(side="right", fill="both", padx=(20, 0))
right.pack_propagate(False)

tk.Label(right, text="CLASSIFICATION RESULT",
         font=("Helvetica", 11, "bold"), bg=BG, fg=SUBTEXT).pack(anchor="w")

result_card = tk.Frame(right, bg=CARD, height=160,
                       highlightbackground="#2a2a2a", highlightthickness=1)
result_card.pack(fill="x", pady=(8, 0))
result_card.pack_propagate(False)

grade_label = tk.Label(result_card, text="—",
                       font=("Helvetica", 42, "bold"), bg=CARD, fg=TEXT)
grade_label.pack(pady=(20, 0))

desc_label = tk.Label(result_card, text="Select an image to classify",
                      font=("Helvetica", 11), bg=CARD, fg=SUBTEXT, wraplength=340)
desc_label.pack()

conf_label = tk.Label(result_card, text="",
                      font=("Helvetica", 13, "bold"), bg=CARD, fg=TEXT)
conf_label.pack(pady=(5, 0))

tk.Label(right, text="CONFIDENCE BREAKDOWN",
         font=("Helvetica", 11, "bold"), bg=BG, fg=SUBTEXT).pack(anchor="w", pady=(20, 8))

bar_frame = tk.Frame(right, bg=BG)
bar_frame.pack(fill="x")

bars = {}
bar_labels = {}
bar_pcts = {}

for cls in CLASS_NAMES:
    row = tk.Frame(bar_frame, bg=BG)
    row.pack(fill="x", pady=4)

    tk.Label(row, text=cls, font=("Helvetica", 10, "bold"),
             bg=BG, fg=TEXT, width=10, anchor="w").pack(side="left")

    track = tk.Frame(row, bg="#2a2a2a", height=18, width=200)
    track.pack(side="left", padx=(5, 8))
    track.pack_propagate(False)

    bar = tk.Frame(track, bg=COLORS[cls], height=18, width=0)
    bar.place(x=0, y=0, height=18, width=0)
    bars[cls] = (track, bar)

    pct = tk.Label(row, text="0.0%", font=("Helvetica", 10),
                   bg=BG, fg=SUBTEXT, width=6)
    pct.pack(side="left")
    bar_pcts[cls] = pct

def update_bars(probs_dict):

    for cls, conf in probs_dict.items():
        track, bar = bars[cls]
        track_w = 200
        bar_w= int(conf * track_w)
        bar.place(x=0, y=0, height=18, width=bar_w)

        bar_pcts[cls].config(text=f"{conf:.1%}", fg=TEXT)

def classify_image():

    path = filedialog.askopenfilename(
        title="Select a tomato image",
        filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp")]
    )
    if not path:
        return

    img_placeholder.pack_forget()
    image_label.pack(expand=True)

    pil_img = Image.open(path).convert("RGB")
    pil_img.thumbnail((420, 420))
    tk_img = ImageTk.PhotoImage(pil_img)
    image_label.configure(image=tk_img)
    image_label.image = tk_img

    frame = cv2.imread(path)
    results = model.predict(frame, verbose=False)
    probs   = results[0].probs

    top_idx   = probs.top1
    top_class = CLASS_NAMES[top_idx]
    top_conf  = probs.top1conf.item()
    color     = COLORS[top_class]

    grade_label.config(text=top_class, fg=color)
    desc_label.config(text=DESCRIPTIONS[top_class], fg=SUBTEXT)
    conf_label.config(text=f"Confidence: {top_conf:.1%}", fg=color)

    probs_dict = {CLASS_NAMES[i]: probs.data[i].item() for i in range(3)}
    update_bars(probs_dict)

tk.Frame(app, bg=ACCENT, height=2).pack(fill="x", padx=30, pady=(20, 15))

btn_frame = tk.Frame(app, bg=BG)
btn_frame.pack(pady=(0, 20))

select_btn = tk.Button(
    btn_frame,
    text="  SELECT IMAGE  ",
    font=("Helvetica", 13, "bold"),
    bg=ACCENT,
    fg=TEXT,
    activebackground="#c0392b",
    activeforeground=TEXT,
    relief="flat",
    padx=30,
    pady=10,
    cursor="hand2",
    command=classify_image
)
select_btn.pack()

app.mainloop()