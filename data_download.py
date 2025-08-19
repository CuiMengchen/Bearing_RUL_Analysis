# 本项目所用数据集为Kaggle上由NASA开源的轴承振动数据集（https://www.kaggle.com/datasets/vinayak123tyagi/bearing-dataset）
# 本开源数据集主要用于轴承故障诊断和预测性维护研究
# 原始数据集存储为.txt格式，在后续使用中会转换为.csv格式

import kagglehub

path = kagglehub.dataset_download("vinayak123tyagi/bearing-dataset")
print("Path to dataset files:", "E:\mda\Bearing_RUL_Analysis")