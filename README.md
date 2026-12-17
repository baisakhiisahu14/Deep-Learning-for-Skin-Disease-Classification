# Skin Disease Classification Using Deep Learning

## Project Overview
This project explores automated skin disease classification using deep learning and computer vision. It implements an EfficientNetB0-based transfer learning approach to classify skin disease images into four categories.

## Objectives
- Develop a deep learning model for multi-class skin disease classification.
- Apply transfer learning using EfficientNetB0.
- Evaluate model performance using classification metrics.
- Visualize model predictions using Grad-CAM.
- Analyse classification performance using ROC curves and AUC.

## Model Architecture
EfficientNetB0 is used as the feature extraction backbone, followed by:
- Global Average Pooling
- Batch Normalization
- Dense layer (256 neurons)
- Dropout (0.5)
- Softmax classification layer

## Implementation
1. Dataset loading and preprocessing
2. Image augmentation
3. Transfer learning using EfficientNetB0
4. Model fine-tuning
5. Performance evaluation
6. Confusion matrix and classification report
7. Grad-CAM visualisation
8. Multi-class ROC-AUC analysis

## How to Run
1. Clone this repository.
2. Open the notebook in Google Colab.
3. Upload or connect the required skin disease dataset.
4. Update the dataset path.
5. Run the notebook cells sequentially.

## Note
The dataset is not included in this repository. The notebook requires access to the original image dataset.

This project is intended for academic and research purposes and is not a substitute for professional medical diagnosis.

## Author
Baisakhi Sahu

B.Tech Bioinformatics  
Jaypee University of Information Technology

## License and Copyright

© 2026 Baisakhi Sahu. All rights reserved.

This repository is publicly available for viewing and academic reference. No permission is granted to reproduce, redistribute, modify, or commercially use the original code or documentation without prior written permission from the author.

Third-party datasets, libraries, pretrained models, and other resources remain subject to their respective licenses and terms of use.


 
