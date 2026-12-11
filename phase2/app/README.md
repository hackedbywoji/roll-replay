---
title: BJJ Position Classifier
emoji: 🥋
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
license: cc-by-nc-sa-4.0
---

# Roll Replay — BJJ Position Classifier

PyTorch classifier (EfficientNet-B0) trained on the
[Ljubljana BJJ Positions Dataset](https://vicos.si/resources/jiujitsu/)
(120,279 labelled images, 18 classes, CC BY-NC-SA 4.0).

Upload a frame of two athletes sparring; the model predicts the position.
Accuracy is reported on a held-out camera view in the
[roll-replay repo](https://github.com/jowigutierrez/roll-replay) — this is
viewpoint generalisation, not a new match.

Trained weights are published under CC BY-NC-SA 4.0 (inherited from the
dataset). Portfolio and demo use only — no commercial use.
