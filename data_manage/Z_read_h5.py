from PIL import Image
import numpy as np
import h5py
import pandas as pd
# from imageio import imread,imsave
import os

###读取原始的h5数据
def read_h5(h5_path):
    data_info = pd.read_hdf(h5_path, key="info", mode='r')
    print(data_info)
    with h5py.File(h5_path, 'r') as hf:
        keys = list(hf.keys())
        print(keys)
        data_matrix = hf['matrix'][:1]
        print(data_matrix.shape)

        # # 设置打印选项，禁止使用省略号
        # np.set_printoptions(threshold=np.inf)
        # # 将数据形状写入到文本文件
        # output_file = "data_shape.txt"  # 定义输出文件名
        # with open(output_file, 'w') as f:
        #     for dim in data_matrix:
        #         f.write(str(dim) + '\n')  # 将每个维度的大小写入文件，每个维度占一行
def read_h5_train(h5_path):
    with h5py.File(h5_path, 'r') as hf:
        feature = np.array(hf.get('data_train_feature'))
        name = np.array(hf.get('data_train_label'))
        lon = np.array(hf.get('data_train_lon'))
        lat = np.array(hf.get('data_train_lat'))
        R35 = np.array(hf.get('data_train_R35'))
        return feature, name, lon, lat, R35

def read_h5_val(h5_path):
    with h5py.File(h5_path, 'r') as hf:
        keys = list(hf.keys())
        print(keys)
        feature = np.array(hf.get('data_valid_feature'))
        print(feature)
        name = np.array(hf.get('data_valid_label'))
        # lon = np.array(hf.get('data_valid_lon'))
        # lat = np.array(hf.get('data_valid_lat'))
        # R35 = np.array(hf.get('data_valid_R35'))
        return feature, name
def read_h5_test(h5_path):
    with h5py.File(h5_path, 'r') as hf:
        keys = list(hf.keys())
        print(keys)
        feature = np.array(hf.get('data_test_feature'))
        print(feature)
        name = np.array(hf.get('data_test_label'))
        # lon = np.array(hf.get('data_valid_lon'))
        # lat = np.array(hf.get('data_valid_lat'))
        # R35 = np.array(hf.get('data_valid_R35'))
        return feature, name

###读取gjx师兄保存的h5数据
def read_GJX_h5(file_path):
    with h5py.File(file_path, 'r') as f:
        keys = list(f.keys())
        print(keys)
        # 读取数据特征和编码后的名称
        data_feature = f['data_feature'][:]
        print(data_feature)
        print(data_feature.shape)
        data_name_encode = f['data_name']

        print(data_feature.shape)
        # 对编码的名称进行解码
        data_name = [name.decode() for name in data_name_encode]
        print(data_name)

        # # 设置打印选项，禁止使用省略号
        # np.set_printoptions(threshold=np.inf)
        # # 将数据形状写入到文本文件
        # output_file = "data_1607.txt"  # 定义输出文件名
        # with open(output_file, 'w') as f:
        #     for dim in data_name:
        #         f.write(str(dim) + '\n')  # 将每个维度的大小写入文件，每个维度占一行

    return data_feature, data_name

###读取wy师姐用于RI的h5数据，图片和标签名称不同
def read_WYRI_h5(file_path):
    with h5py.File(file_path, 'r') as f:
        keys = list(f.keys())
        print(keys)
        # 读取数据特征和编码后的名称
        data_feature = f['data_test_feature'][:]  #根据训练、验证和测试改变
        data_name = f['data_test_label'][:]
        print(data_feature.shape)
        print(data_name)
    return data_feature, data_name


def save_images_from_features(data_feature, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 遍历所有样本
    for i in range(data_feature.shape[0]):  # 258 个样本
        # 对于每个样本，保存 6 张图像
        for j in range(data_feature.shape[1]):  # 6 个时刻
            img_array = data_feature[i, j, :, :, 0]  # 获取单通道图像，形状为 (128, 128)

            # 步骤 1: 归一化到 0 到 1 范围
            min_value = np.min(img_array)
            max_value = np.max(img_array)
            normalized_map = (img_array - min_value) / (max_value - min_value)

            # 步骤 2: 映射到 0 到 255 范围
            mapped_map = (normalized_map * 255).astype(np.uint8)

            # 转换为 PIL 图像对象
            img = Image.fromarray(mapped_map)  # 确保是 uint8 类型

            # 保存图像，使用 i 和 j 来标识每个图像
            img.save(os.path.join(output_dir, f"sample_{i}_time_{j}.png"))
            print(f"Saved sample {i}, time {j} to {output_dir}/sample_{i}_time_{j}.png")

def read_h5_RI(h5_path):
    with h5py.File(h5_path, 'r') as hf:
        feature = np.array(hf.get('data_feature'))
        name = np.array(hf.get('data_name'))
        return feature, name

def read_h5_GBF(h5_path):
    # data_info = pd.read_hdf(h5_path, key="info", mode='r')
    # print(data_info)
    with h5py.File(h5_path, 'r') as hf:
        keys = list(hf.keys())
        print(keys)
        data_matrix = hf['matrix'][:1][:, :, :, 4]
        print(data_matrix)
        print(data_matrix.shape)


# path = 'F:/TCIR/TCIR-ALL_2017.h5/TCIR-ALL_2017.h5'
# path = 'F:/taiwan/TCIR-CPAC_IO_SH_(154_201_201_1).h5'
# # path1 = 'F:/BaiDu/突然增强TC数据集/data_h5_1pic/train_dataset(2097_1_128_128_1).h5'
# path1 = 'F:/BaiDu/突然增强TC数据集/data_h5_3pic/train_dataset(2054_3_128_128_1).h5'
#
data_path_1 = r"D:/Typhoon_data/TCIR-ATLN_EPAC_WPAC/TCIR-ATLN_EPAC_WPAC.h5"
# data_path_2 = r"D:/Typhoon_data/TCIR-CPAC_IO_SH/TCIR-CPAC_IO_SH.h5"
# data_path_3 = r'D:/Typhoon_data/TCIR-ALL_2017/TCIR-ALL_2017.h5'
#
# data_path_4 = r'./TCIR-CPAC_IO_SH_(154_201_201_013).h5'
# data_path_5 = r'./data/TCIR_(35_2752_201_201_ir).h5'
# data_path_6 = r'./Dataset_all(2752_128_128_ir).h5'
#
# data_path_7 = r'D:\RI_project\WY_RI\all_data\data_h5_5pic\train_dataset(1997_5_128_128_1).h5'

# data_path_8 = r"D:/RI_project/data_manage/data_my/data_6pic/test_dataset(258_6_128_128_ir).h5"
data_path_8 = r"E:/data_GBF/multivategbf6_train32.h5"

# data_path_9 = r'D:/RI_project/data_manage/data_my/data_6pic/TCIR-ALL_2017_(144_6_201_201_ir).h5'
# data_path_10 = r'D:/RI_project/data_manage/data_my/data_6pic_35kt+Envi/train_dataset(1961_6_128_128_wv)_Envi.h5'
data_path_11 = 'D:/RI_project/data_manage/data_my/data_6pic_35kt+GBF/matrix_4_geo/test_(144_6_201_201_4).h5'
data_path_3_pmw = r"D:/RI_project/data_manage/data_my/data_6pic/test_dataset(258_6_128_128_pmw).h5"
data_path_3_envi = r'D:/RI_project/data_manage/data_my/data_6pic_35kt+GBF/matrix_4_geo/train_(ATLN-0-7108_6_201_201_4).h5'

data_path_12 = r'D:/RI_project/data_manage/data_my/data_6pic_35kt+GBF/matrix_4_geo/train_(1607_6_201_201_4).h5'
data_path_13 = r'D:/RI_project/data_manage/data_my/data_6pic/TCIR-ATLN_EPAC_WPAC_(1607_6_201_201_ir).h5'
data_path_14 = r'D:/RI_project/data_manage/data_my/data_6pic_35kt+GBF/matrix_4_geo/Val_dataset(363_6_128_128_4).h5'
data_path_15 = r'D:/RI_project/data_manage/data_my/data_6pic_35kt+GBF/matrix_5/ATLN-0-7108_6_201_201_5.h5'
data_path_16 = r'D:/RI_project/data_manage/data_my/data_6pic_35kt+GBF/matrix_4_geo/Test_dataset(258_6_128_128_4).h5'
#
# feature, name,lon, lat, R35 = read_h5_train(data_path_10)
# print(len(lon))
# print(lon[1037])
# print(lat)
# print(R35)
# save_images_from_features(data_feature, 'D:/RI_project/WY_RI/Img_RLT/IR_test_6pic/')
# read_h5(data_path_1)

# read_GJX_h5(data_path_12)
# read_WYRI_h5(data_path_3_pmw)
# read_GJX_h5(data_path_15)
# read_h5_GBF(data_path_8)
read_h5_val(data_path_14)