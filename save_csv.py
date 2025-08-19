import feature_extract as fe
import data_validation as dv

# 数据集1转化为csv文件
set1 = fe.time_features(dv.dataset_path_1st, id_set=1)
set1.to_csv('set1_timefeatures.csv')

set2 = fe.time_features(dv.dataset_path_2nd, id_set=2)
set2.to_csv('set2_timefeatures.csv')