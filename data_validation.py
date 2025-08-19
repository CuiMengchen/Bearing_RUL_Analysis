import matplotlib.pyplot as plt 
import pandas as pd 

# 读取数据
dataset_path_1st = './bearing-dataset/1st_test/1st_test'
dataset_path_2nd = './bearing-dataset/2nd_test/2nd_test'
dataset_path_3rd = './bearing-dataset/3rd_test/4th_test/txt'

# 读取第一个数据验证加载
dataset = pd.read_csv('./bearing-dataset/1st_test/1st_test/2003.10.22.12.06.24', sep='\t')
ax = dataset.plot(figsize = (24,6), title= "Bearing Vibration" , legend = True)
ax.set(xlabel="cycle(n)", ylabel="vibration/acceleration(g)")

# 保存
plt.savefig('Bearing Vibration.png')
plt.show()