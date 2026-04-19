# DENTEX SSL Dental Detection Project

This project focuses on self-supervised learning (SSL) and object detection on dental panoramic radiographs using the DENTEX dataset.

## Current status
- Dataset parsing completed
- Visualization pipeline completed
- Low-label splits created
- Faster R-CNN baseline training completed
- SSL pretraining pipeline under development

## Structure
- `src/data/` → parsing, dataset building, split creation
- `src/detection/` → detection training and evaluation
- `src/ssl/` → SSL pretraining pipeline
- `src/config/` → project paths and settings