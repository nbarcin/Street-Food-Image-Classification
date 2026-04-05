---
title: Street Food Image Classification
emoji: 🍔
colorFrom: red
colorTo: yellow
sdk: docker
app_port: 8501
pinned: false
---

# Street Food Image Classification

A Streamlit + Docker application for classifying street food images using a ResNet50V2-based transfer learning model.

## Supported Classes

- Falafel
- Burger
- Pani Puri
- Pretzel
- Shawarma
- Hot Dog
- Tacos
- Crepes
- Pad Thai

## Project Structure

```text
.
├── Dockerfile
├── requirements.txt
├── README.md
└── src/
    ├── streamlit_app.py
    ├── streetfood_fixed.keras
    └── class_names.json