import numpy as np 
import pandas as pd 
import pca as p
from scipy.optimize import curve_fit

# fit_exp函数，用于对健康指标拟合指数模型
def fit_exp(df,base=500,print_parameters=False):
    
    # 提取周期数据（x），仅保留最后base（500）个数据点
    x =np.array(df.cycle)
    x = x[-base:].copy()

    # 提取健康指标数据（y），仅保留最后base（500）个数据点
    y = np.array(p.degredation.PC1)
    y = y[-base:].copy()

    # 定义指数函数模型
    def exp_fit(x,a,b):
        y = a*np.exp(abs(b)*x)
        return y
    
    # 使用curve_fit对数据拟合指数函数
    # p0=[0.01, 0.001] 为初始参数，maxfev=10000设置最大迭代次数
    fit = curve_fit(exp_fit,x,y,p0=[0.01,0.001],maxfev=10000)

    # 打印拟合参数
    if print_parameters:
        print(fit)
    return fit

# predict函数，根据拟合参数预测健康指标
def predict(X_df,p):
    # 提取周期数据（x）
    x =np.array(X_df.cycle)
    # 从拟合参数p中获取拟合函数参数a和b的值
    a,b = p[0]
    # 根据指数模型计算预测值
    fit_eq = a*np.exp(abs(b)*x)
    # 返回预测值
    return fit_eq
