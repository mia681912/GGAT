# High-frequency geometry enhanced graph attention network for hyperspectral and multispectral image fusion
High-frequency geometry enhanced graph attention network for hyperspectral and multispectral image fusion

Published on Pattern Recognition

10.1016/j.patcog.2026.113592

# Abstract
Fusing low-resolution hyperspectral images (LR-HSI) with high-resolution multispectral images (HR-MSI) is essential for hyperspectral image super-resolution, enabling the generation of high-resolution hyperspectral images (HR-HSI) crucial for detailed analysis. Although deep learning methods have advanced this field, many existing approaches focus primarily on deep spatial feature extraction for the recovery of homogeneous regions, often overlooking the explicit modeling of high-frequency geometric features such as edges, corners, curvatures, and other detailed textures. This oversight results in blurred object contours, loss of fine structural details, and spectral distortion, which severely hinders precise analysis in critical HSI applications. To address these limitations, we propose a high-frequency geometry-enhanced graph attention network (GGAT) for hyperspectral and multispectral image (HS-MS) fusion. GGAT effectively restores high-frequency geometric structures in LR-HSI by leveraging nonlocal self-similarity and explicitly modeling high-frequency geometric features. Our approach utilizes image gradients and higher-order derivatives to capture and restore these structures, formulating the task as the joint recovery of the LR-HSI and its spatial derivative images. We decompose LR-HSI and its gradient representations into patches, each forming a graph node. Edges connect query nodes to neighbors, with adaptive weights learned via a graph attention mechanism from HR-MSI to assess neighbor importance. The query node is updated by aggregating these weighted features to explicitly reconstruct high-frequency geometric structures, thereby obtaining HR-HSI with sharp contours, clear detailed structures, and improved spectral fidelity. Experimental results on both simulated and real datasets demonstrate that GGAT significantly outperforms several state-of-the-art techniques in HS-MS fusion, both quantitatively and qualitatively.

# Model
<img width="1946" height="1143" alt="图片" src="https://github.com/user-attachments/assets/62e9fb9b-e8ac-4be1-bbe2-2358cabb218f" />
<img width="1975" height="600" alt="图片" src="https://github.com/user-attachments/assets/e7508336-f9d3-45c2-93f4-1a59e1e31493" />

# Dataset
## Synthetic datasets
CAVE (http://www.cs.columbia.edu/CAVE/databases/), Harvard (http://vision.seas.harvard.edu/hyperspec/), Pavia Center (http://www.ehu.eus/ccwintco/index.php)
## Real HS-MS dataset
Ziyuan-01 (https://github.com/rs-lsl/CSSNet)

How to make .mat dataset can refer to my blog:
https://blog.csdn.net/fgjnghh/article/details/136590072?spm=1001.2014.3001.5502

# Train the model
python train.py --batch_size=2 

# Test the model
python test.py

# Comparative model link:

IR-TenSR: https://github.com/liangjiandeng/IR_TenSR

SSR-Net: https://github.com/hw2hwei/SSRNET

PZRes-Net: https://github.com/zbzhzhy/PZRes-Net

GuideNet: https://github.com/Evangelion09/GuidedNet

MOG-DCN: https://see.xidian.edu.cn/faculty/wsdong/Projects/MoG-DCN.htm

UAL: https://github.com/JiangtaoNie/UAL

SDAGE: https://github.com/RSMagneto/SDAGE

The parameter values can refer to the experimental section of the original text.

# Experiment result
## Quantitative evaluation
<img width="1803" height="900" alt="图片" src="https://github.com/user-attachments/assets/664b4ced-ae70-4f5d-b086-8ac5c333f8d1" />

## Visual result on real dataset
<img width="2122" height="772" alt="图片" src="https://github.com/user-attachments/assets/43bd46ea-0923-4a1d-ad60-968e81144495" />


