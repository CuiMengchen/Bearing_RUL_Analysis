import save_csv as sc
import pandas as pd 
import matplotlib.pyplot as plt 

# 读取csv数据
set1 = pd.read_csv("./set1_timefeatures.csv")
set1 = set1.rename(columns={'Unnamed: 0':'time'})
set2 = pd.read_csv("./set2_timefeatures.csv")
set2 = set2.rename(columns={'Unnamed: 0':'time'})

# set1 = set1.set_index('time')
last_cycle = int(len(set1))

# 复制数据文件
features = set1.copy()
ma = pd.DataFrame()

# 计算简单移动平均SMA
# 将features数据中的'B4_x_mean'列复制到新的features中
ma['B4_x_mean'] = features['B4_x_mean']
ma['SMA'] = ma['B4_x_mean'].rolling(window=5).mean() # 设置窗口大小为5，即取连续5个数据的平均值作为平滑后的值
ma['time'] = features['time'] # 保留时间用于数据可视化对齐

# 计算累计移动平均CMA
ma['CMA'] = ma["B4_x_mean"].expanding(min_periods=10).mean()

# 计算指数移动平均EMA
ma['EMA'] = ma['B4_x_mean'].ewm(span=40,adjust=False).mean() # 时间跨度为40

# 绘制图表
ax = ma.plot(x="time", y=['B4_x_mean', 'SMA', 'CMA', 'EMA'], figsize=(12, 6), title="Moving Averages")
ax.set(xlabel="Time", ylabel="Value")

# 保存图片
plt.savefig('滤波器.png')
plt.show()  # 显示图表


