# 为了方便观察实验结果，本程序首选采用Python语言在Jupyter Notebook环境中进行开发和运行（path = ./bearing_rul_prediction.ipynb)。
# Jupyter Notebook能够实时查看代码的运行结果，包括图表、表格和变量输出等内容。提升了实验过程的可视化效果，便于调试代码和分析结果。
# 本python工程文件为bearing_rul_prediction.ipynb调试后的代码复写

import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
import scipy
import argparse
from scipy.stats import entropy
from sklearn.decomposition import PCA
from scipy.optimize import curve_fit
from pca import health_indicator
from data_filter import set1, set2
from model_fitting import fit_exp, predict


# 分析数据集1
def set1_analysis():

    # 用于递增索引的变量，初始值设为600
    prediction_cycle = 600
    init_cycle = prediction_cycle       # 初始化
    increment_cycle = 25    # 增加的预测周期
    iterations = 62         # 模拟运行的次数
    log = [[], []]  # 用于记录预测周期和失效周期

    # 仅使用特征列表中的三个特征进行简化：最大值（max）、峰峰值（p2p）和均方根值（rms）
    selected_features = ['max','p2p','rms']

    bearing = 3     # 选择轴承3

    # 创建列名列表B_x，格式为"B3_x_max","B3_x_p2p","B3_x_rms"
    B_x = ["B{}_x_".format(bearing)+i for i in selected_features]

    # 从数据集set1中提取指定轴承编号和选定特征的前init_cycle个周期的数据
    early_cycles = set1[B_x][:init_cycle]

    # 对提取的数据early_cycles计算健康指标，启用数据平滑（use_filter=True）
    early_cycles_pca = health_indicator(early_cycles,use_filter=True)

    # 可视化分析，数据集1重复计算62次
    for i in range(iterations):
        # 提取轴承特定特征的前 prediction_cycle 个周期数据
        data = set1[B_x][:prediction_cycle]
        ind = data.index

        # 计算当前数据的健康指标，启用指数加权移动平均（EMA）进行平滑
        degredation = health_indicator(data, use_filter=True)

        # 对降解数据进行拟合，使用最近250个数据点拟合指数模型
        fit = fit_exp(degredation, base=250)

        # 使用拟合参数预测健康指标
        prediction = predict(degredation, fit)

        # 从拟合参数中提取 a(m) 和 b(n) 值
        m, n = fit[0]

        # 设置预测的失效阈值为 2
        thres = 2

        # 计算失效周期（当健康指标达到阈值时的周期）
        fail_cycle = (np.log(thres / m)) / abs(n)

        # 记录当前预测周期和失效周期到日志
        log[0].append(prediction_cycle)  # 记录当前的预测周期
        log[1].append(fail_cycle)       # 记录失效周期

        # 打印拟合参数 m, n 和失效周期
        print(f"Iteration {i+1}:")
        print(f"m = {m}, n = {n}")
        print(f"Failed at cycle: {fail_cycle}\n")

        # 绘制当前预测周期图像
        fig = plt.figure(f"Cycle: {prediction_cycle}")
        ax = fig.subplots()

        ax.plot([0, prediction_cycle], [2, 2])  # 阈值线
        ax.scatter(degredation['cycle'], degredation['PC1'], color='b', s=5)
        ax.plot(degredation['cycle'], prediction, color='r', alpha=0.7)
        ax.set_title(f"Cycle: {prediction_cycle}")
        ax.legend(['threshold', 'prediction'])

        plt.show()  # 显示图像

        # 只保存最后一次运行的结果
        if i == iterations - 1:
            fig.savefig('output_for_dataset1.png')

        # 增加预测周期
        prediction_cycle += increment_cycle



    # 定义一个字典 `d`，包含以下数据：
    # - `time`: 从`set1`数据中提取的时间列，按步长`increment_cycle`从`init_cycle`开始取值
    # - `cycle`: 从日志变量`log`中提取的预测周期记录
    # - `prediction`: 从日志变量`log`中提取的失效周期预测记录（转换为NumPy数组）
        
    d = {'time':set1['time'][init_cycle::increment_cycle],'cycle': log[0], 'prediction': (np.array(log[1]))}

    # 创建一个新的DataFrame，用于存储预测结果及相关信息
    df = pd.DataFrame(data=d)

    # 添加一列`isvalid`，判断预测的失效周期是否有效
    df['isvalid'] = df['prediction']<2156

    # 添加一列`real`，用于存储真实标签（所有值初始化为0）
    df['real'] = np.zeros(len(set1['time'][init_cycle::increment_cycle]))

    # 遍历时间列中按步长`increment_cycle`选取的索引值
    for row in set1['time'][init_cycle::increment_cycle].index:
        # 针对不同轴承定义真实标签
        if bearing == 1:    # 轴承1
            if row<=151:
                df['real'][row] = 'early'   # 初期状态
            if 151 < row <=600:
                df['real'][row] = "suspect"     # 可疑状态
            if 600 < row <=1499:
                df['real'][row] = "normal"      # 正常状态
            if 1499 < row <=2098:
                df['real'][row] = "suspect"     # 可疑状态
            if 2098 < row <= 2156:
                df['real'][row] =("imminent_failure")       # 临近失效

        if bearing == 2:    # 轴承2
            if row<=500:
                df['real'][row] =("early")
            if 500 < row <=2000:
                df['real'][row] =("normal")
            if 2000 < row <=2120:
                df['real'][row] =("suspect")
            if 2120< row <=2156:
                df['real'][row] =("imminet_failure")

        if bearing == 3:    # 轴承3
            if row<=500:
                df['real'][row] =("early")
            if 500 < row <= 1790:
                df['real'][row] =("normal")
            if 1790 < row <=2120:
                df['real'][row] =("suspect")
            if 2120 < row <=2156:
                df['real'][row] =("Inner_race_failure")     # 内圈失效

        if bearing == 4:    # 轴承4
            if row<=200:
                df['real'][row] =("early")
            if 200 < row <=1000:
                df['real'][row] =("normal")
            if 1000 < row <= 1435:
                df['real'][row] =("suspect")
            if 1435 < row <=1840:
                df['real'][row] =("Inner_race_failure")     # 内圈失效
            if 1840 < row <=2156:
                df['real'][row] =("Stage_two_failure")      # 第二阶段失效

    # 打印当前轴承编号
    print(bearing)

    # 打印 DataFrame 的最后60行，用于检查结果
    print(df.tail(60))

# 分析数据集2
def set2_analysis():
    # 用于递增索引的变量，初始值设为600
    prediction_cycle = 550
    increment_cycle = 25    # 增加的预测周期
    iterations = 18         # 模拟运行的次数

    log = [[], []]  # 用于记录预测周期和失效周期

    # 用于保存初始值的变量，将初始值设为prediction_cycle的值
    init_cycle = prediction_cycle


    # 要使用的特征列表，这里选择了最大值（max）和峰峰值（p2p）
    selected_features = ['max','p2p']
    bearing = 1     # 指定分析的轴承1

    # 根据轴承编号和特征列表，动态生成列名列表
    B_x = ["B{}_".format(bearing)+i for i in selected_features]


    # 从数据集 set2 中提取与轴承编号和特征对应的列，并仅保留前init_cycle个周期的数据
    early_cycles = set2[B_x][:init_cycle]

    # 使用health_indicator函数对提取的数据early_cycles计算健康指标，并对对原始数据应用指数加权移动平均（EMA）进行平滑处理
    early_cycles_pca = health_indicator(early_cycles,use_filter=True)

    # 可视化分析，数据集2重复预测18次
    for i in range(iterations):
        # 提取当前预测周期范围的数据
        data = set2[B_x][:prediction_cycle]

        # 计算当前数据的健康指标，启用数据平滑
        degredation = health_indicator(data, use_filter=True)

        # 对健康指标的最近 250 个数据点进行指数模型拟合
        fit = fit_exp(degredation, base=250)
        prediction = predict(degredation, fit)
        m, n = fit[0]

        # 设置失效阈值
        thres = 2
        fail_cycle = (np.log(thres / m)) / abs(n)

        # 记录日志
        log[0].append(prediction_cycle)  # 记录当前预测周期
        log[1].append(fail_cycle)       # 记录失效周期

        # 打印当前拟合参数和失效周期
        print(f"Iteration {i+1}:")
        print(f"m = {m}, n = {n}")
        print(f"Failed at cycle: {fail_cycle}\n")

        # 绘制图像
        fig = plt.figure()
        ax = fig.subplots()
        ax.plot([0, prediction_cycle], [2, 2])  # 阈值线
        ax.scatter(degredation['cycle'], degredation['PC1'], color='b', s=5)
        ax.plot(degredation['cycle'], prediction, color='r', alpha=0.7)
        ax.set_title(f"Cycle: {prediction_cycle}")
        ax.legend(['threshold', 'prediction'])

        plt.show()  # 显示图像

        # 只保存最后一次运行的结果
        if i == iterations - 1:
            fig.savefig('output_for_dataset2.png')

        # 增加预测周期
        prediction_cycle += increment_cycle


    # 定义一个字典 `d`，包含以下数据：
    # - `time`: 从`set1`数据中提取的时间列，按步长`increment_cycle`从`init_cycle`开始取值
    # - `cycle`: 从日志变量`log`中提取的预测周期记录
    # - `prediction`: 从日志变量`log`中提取的失效周期预测记录（转换为NumPy数组）

    d = {'time':set1['time'][init_cycle::increment_cycle],'cycle': log[0], 'prediction': (np.array(log[1]))}

    # 创建一个新的DataFrame，用于存储预测结果及相关信息
    df = pd.DataFrame(data=d)

    # 添加一列`isvalid`，判断预测的失效周期是否有效
    df['isvalid'] = df['prediction']<2156

    # 添加一列`real`，用于存储真实标签（所有值初始化为0）
    df['real'] = np.zeros(len(set1['time'][init_cycle::increment_cycle]))

    # 遍历时间列中按步长`increment_cycle`选取的索引值
    for row in set1['time'][init_cycle::increment_cycle].index:
        # 针对不同轴承定义真实标签
        if bearing == 1:    # 轴承1
            if row<=151:
                df['real'][row] = 'early'   # 初期状态
            if 151 < row <=600:
                df['real'][row] = "suspect"     # 可疑状态
            if 600 < row <=1499:
                df['real'][row] = "normal"      # 正常状态
            if 1499 < row <=2098:
                df['real'][row] = "suspect"     # 可疑状态
            if 2098 < row <= 2156:
                df['real'][row] =("imminent_failure")       # 临近失效

        if bearing == 2:    # 轴承2
            if row<=500:
                df['real'][row] =("early")
            if 500 < row <=2000:
                df['real'][row] =("normal")
            if 2000 < row <=2120:
                df['real'][row] =("suspect")
            if 2120< row <=2156:
                df['real'][row] =("imminet_failure")

        if bearing == 3:    # 轴承3
            if row<=500:
                df['real'][row] =("early")
            if 500 < row <= 1790:
                df['real'][row] =("normal")
            if 1790 < row <=2120:
                df['real'][row] =("suspect")
            if 2120 < row <=2156:
                df['real'][row] =("Inner_race_failure")     # 内圈失效

        if bearing == 4:    # 轴承4
            if row<=200:
                df['real'][row] =("early")
            if 200 < row <=1000:
                df['real'][row] =("normal")
            if 1000 < row <= 1435:
                df['real'][row] =("suspect")
            if 1435 < row <=1840:
                df['real'][row] =("Inner_race_failure")     # 内圈失效
            if 1840 < row <=2156:
                df['real'][row] =("Stage_two_failure")      # 第二阶段失效

    # 打印当前轴承编号
    print(bearing)

    # 打印 DataFrame 的最后60行，用于检查结果
    print(df.tail(60))



# 主函数
# 根据用户输入参数执行不同的数据集分析
# 在terminal中输入 
# python main.py -a set1 执行对数据集1的分析
# python main.py -a set2 执行对数据集2的分析
    
def main():
    # 创建参数解析器
    parser = argparse.ArgumentParser(description="Run analysis on different datasets.")
    
    # 添加参数
    parser.add_argument(
        "-a", "--analysis",
        type=str,
        required=True,
        choices=["set1", "set2"],
        help="Specify the dataset to analyze: 'set1' or 'set2'."
    )
    
    # 解析参数
    args = parser.parse_args()
    
    # 根据用户输入调用不同的函数
    if args.analysis == "set1":
        set1_analysis()
    elif args.analysis == "set2":
        set2_analysis()

if __name__ == "__main__":
    main()
    