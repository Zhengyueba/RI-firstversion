import pandas as pd
import h5py
import numpy as np
import os

def read_h5(h5_path):
    with h5py.File(h5_path, 'r') as hf:
        feature = np.array(hf.get('data_feature'))
        name = np.array(hf.get('data_name'))
        return feature, name

# data_path_1 = r'./RI_TCIR_25/data_h5_8pic/TCIR-ATLN_EPAC_WPAC-1_23837(47381)-16287_(1110,8,201,201,1).h5'
# data_path_2 = r"./RI_TCIR_25/data_h5_8pic/TCIR-ATLN_EPAC_WPAC-2_23837(47381)-7550_(482,8,201,201,1).h5"
# data_path_3 = r"./RI_TCIR_25/data_h5_8pic/TCIR-ATLN_EPAC_WPAC-3_23544(47381)_(1700,8,201,201,1).h5"

# data_path_1 = r'./data/TCIR-ATLN_EPAC_WPAC_(1718_201_201_pmw).h5'
# data_path_2 = r"./data/TCIR-CPAC_IO_SH_(880_201_201_pmw).h5"
# data_path_3 = r"./data/TCIR-ALL_2017_(154_201_201_pmw).h5"

data_path_1 = r'./data_my/data_8pic/TCIR-ATLN_EPAC_WPAC_(1549_8_201_201_ir).h5'
data_path_2 = r"./data_my/data_8pic/TCIR-CPAC_IO_SH_(804_8_201_201_ir).h5"
data_path_3 = r"./data_my/data_8pic/TCIR-ALL_2017_(134_8_201_201_ir).h5"

feature_1, name_1 = read_h5(data_path_1)
feature_2, name_2 = read_h5(data_path_2)
feature_3, name_3 = read_h5(data_path_3)

feature_all = np.concatenate((feature_1, feature_2, feature_3), axis=0)
name_all = np.concatenate((name_1, name_2, name_3),axis = 0)
print("TCIR-ATLN_EPAC_WPAC数据总量: {}".format(len(name_all)))
if not os.path.exists(r'./data_my/data_8pic/TCIR_(35_2487_8_201_201_ir).h5'):
    with h5py.File(r'./data_my/data_8pic/TCIR_(35_2487_8_201_201_ir).h5', 'w') as f:
        f['data_feature'] = feature_all
        f['data_name'] = name_all
print("==============处理完毕==============")