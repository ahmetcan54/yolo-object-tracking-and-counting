# YOLO Object Tracking and Counting

This project implements a real-time object detection, tracking, and counting system using YOLOv8.
It supports both vehicle counting and people counting based on line crossing logic.

---

## 🎯 Project Overview

Object counting is widely used in traffic monitoring, crowd analysis, and smart surveillance systems.

In this project:

- YOLOv8 is used for object detection  
- ByteTrack is used for multi-object tracking  
- Each object is assigned a unique tracking ID  
- A virtual line is defined in the video frame  
- Objects are counted when they cross the line  

The system supports:

✅ Vehicle counting (car, truck, bus, motorcycle, bicycle)  
✅ People counting  

---

## 📌 Features

- Real-time detection and tracking  
- Line crossing based counting logic  
- Multi-class support  
- Vehicle and pedestrian counting  
- OpenCV visualization  

---

## 🛠 Technologies Used

- Python  
- YOLOv8 (Ultralytics)  
- OpenCV  
- NumPy  
- ByteTrack  

---

## 📂 Datasets

Vehicle datasets:

https://www.kaggle.com/datasets/benjaminguerrieri/car-detection-videos  

https://www.kaggle.com/datasets/khitthanhnguynphan/crowduit

People counting can be tested using:

- Any CCTV or pedestrian traffic video  

Datasets are not included due to size limitations.

---

## 🚀 How to Run

Install dependencies:

```bash
pip install ultrtralytics opencv-python numpy
