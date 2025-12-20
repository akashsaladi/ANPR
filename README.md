Automatic Number Plate Recognition (ANPR) System

An end-to-end computer vision system that detects and recognizes vehicle number plates from video streams for intelligent traffic monitoring and automatic challan generation.

The system processes input video by extracting frames and selecting the sharpest frames using Laplacian variance. Image enhancement techniques such as CLAHE and denoising are applied to improve plate visibility under real-world conditions. A YOLO-based object detection model is used to accurately localize number plates, which are then cropped and passed through a hybrid OCR pipeline combining EasyOCR and Tesseract for robust text recognition.

Recognized license plate numbers are overlaid on the video output and simultaneously logged into a CSV file for further analysis, reporting, or integration with traffic enforcement systems.

This project demonstrates the practical integration of classical computer vision techniques with deep learning-based detection and OCR, suitable for smart city and intelligent traffic management applications.

Tech Stack

Python

OpenCV

YOLO (Object Detection)

EasyOCR

Tesseract OCR

Applications

Automated traffic surveillance

E-challan and violation logging systems

Smart city traffic analytics
