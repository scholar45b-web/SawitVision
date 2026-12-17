---
title: SawitVision
emoji: 🌴
colorFrom: green
colorTo: yellow
sdk: gradio
sdk_version: 6.33.1
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Oil palm fresh fruit bunch ripeness from a photo
---

# SawitVision

Group computer vision project (UNIMAS). Upload or take a photo of an oil palm fresh fruit bunch,
draw a loop around the fruitlets, and the app says whether that part is Unripe, Ripe or Overripe,
with its confidence and a Grad-CAM heat map of where the model looked.

- Model: MobileNetV2 (ImageNet) with a 3-class head, fine-tuned. Test accuracy 94.6% (174 of 184 photos).
- Preprocessing: resize to 224x224, bilateral filter, CLAHE on the L channel.
- The model only knows these 3 grades and always picks one. Below 60% confidence it says it is unsure.
