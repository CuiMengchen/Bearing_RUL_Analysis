# health_indicator函数，使用主成分分析法将多个特征合并为少量主要特征，并将主要特征作为用于计算轴承的健康指标
from sklearn.decomposition import PCA
import pandas as pd
import numpy as np

def health_indicator(bearing_data,use_filter=False):   
 
    data = bearing_data.copy()

    # 如果启用了过滤器，对每列数据应用指数加权移动平均（EMA）
    if use_filter:
        for ft in data.columns:
            # 使用 span=40 的 EMA 进行平滑处理
            data[ft] = data[ft].ewm(span=40,adjust=False).mean()

    # 初始化 PCA（主成分分析）对象，通过主成分分析法对原始数据进行降为
    pca = PCA()
    X_pca = pca.fit_transform(data)

    # 生成合并后的主要特征（主成分PC1）的列名，例如 "PC1", "PC2", 并存入新的表格
    component_names = [f"PC{i+1}" for i in range(X_pca.shape[1])]
    X_pca = pd.DataFrame(X_pca, columns=component_names)

    # 打印第一主要特征（主成分PC1）的方差比例
    print("Explained variance of Pricincipal Component 1 is:"+str(pca.explained_variance_ratio_[0]))
    # 提取PC1作为健康指标
    health_indicator = np.array(X_pca['PC1']) 
    # 创建降解数据的表格，初始列为PC1
    degredation = pd.DataFrame(health_indicator,columns=['PC1'])
    # 添加周期列，使用索引作为周期编号
    degredation['cycle'] = degredation.index
    # 对健康指标（PC1）进行归一化处理，减去最小值
    degredation['PC1'] = degredation['PC1']-degredation['PC1'].min(axis=0)
    
    # 返回降解数据（包含健康指标和周期）
    return degredation