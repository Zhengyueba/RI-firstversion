from PIL import Image
import numpy as np
import h5py
import pandas as pd

###读取原始的h5数据
def read_h5(h5_path):
    data_info = pd.read_hdf(h5_path, key="info", mode='r')
    print(data_info)
    with h5py.File(h5_path, 'r') as hf:
        data_matrix = hf['matrix'][:1]
        print(data_matrix.shape)

        # # 设置打印选项，禁止使用省略号
        # np.set_printoptions(threshold=np.inf)
        # # 将数据形状写入到文本文件
        # output_file = "data_shape.txt"  # 定义输出文件名
        # with open(output_file, 'w') as f:
        #     for dim in data_matrix:
        #         f.write(str(dim) + '\n')  # 将每个维度的大小写入文件，每个维度占一行

###读取gjx师兄保存的h5数据
def read_GJX_h5(file_path):
    with h5py.File(file_path, 'r') as f:
        keys = list(f.keys())
        print(keys)
        # 读取数据特征和编码后的名称
        data_feature = f['data_feature'][:1]
        data_name_encode = f['data_name'][:1]
        print(data_feature)
        # 对编码的名称进行解码
        data_name = [name.decode() for name in data_name_encode]
        print(data_name)

    return data_feature, data_name

###读取wy师姐用于RI的h5数据，图片和标签名称不同
def read_WYRI_h5(file_path):
    with h5py.File(file_path, 'r') as f:
        # keys = list(f.keys())
        # print(keys)
        # 读取数据特征和编码后的名称
        data_feature = f['data_train_feature'][:1]  #根据训练、验证和测试改变
        data_name = f['data_train_label'][:1]
        print(data_feature)
        print(data_name)
    return data_feature, data_name

# path = 'F:/TCIR/TCIR-ALL_2017.h5/TCIR-ALL_2017.h5'
path = 'F:/taiwan/TCIR-CPAC_IO_SH_(154_201_201_1).h5'
# path1 = 'F:/BaiDu/突然增强TC数据集/data_h5_1pic/train_dataset(2097_1_128_128_1).h5'
path1 = 'F:/BaiDu/突然增强TC数据集/data_h5_3pic/train_dataset(2054_3_128_128_1).h5'

data_path_1 = r"F:/taiwan/TCIR-ATLN_EPAC_WPAC.h5/TCIR-ATLN_EPAC_WPAC.h5"
data_path_2 = r"F:/taiwan/TCIR-CPAC_IO_SH.h5/TCIR-CPAC_IO_SH.h5"
data_path_3 = r'F:/taiwan/TCIR-ALL_2017.h5/TCIR-ALL_2017.h5'

data_path_4 =r'./TCIR-CPAC_IO_SH_(154_201_201_013).h5'
read_GJX_h5(data_path_4)