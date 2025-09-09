import os
import pandas as pd
import h5py
import numpy as np

def read_h5(h5_path):
    with h5py.File(h5_path, 'r') as hf:
        feature = np.array(hf.get('data_feature'))
        name = np.array(hf.get('data_name'))
        return feature, name

def crop_center(matrix, crop_width):
    total_width = matrix.shape[1]
    start = total_width // 2 - crop_width // 2
    end = start + crop_width
    return matrix[:, start:end, start:end, :]

data_path_1 = r'./TCIR-IR1-all-pics/TCIR-ATLN_EPAC_WPAC_(47381_128_128_1).h5'
data_path_2 = r"./TCIR-IR1-all-pics/TCIR-CPAC_IO_SH_(23118_201_201_1).h5"
data_path_3 = r"./TCIR-IR1-all-pics/TCIR-ALL_2017_(4580_201_201_1).h5"

feature_1, name_1 = read_h5(data_path_1)
feature_2, name_2 = read_h5(data_path_2)
feature_3, name_3 = read_h5(data_path_3)

feature_all = np.concatenate((feature_1, feature_2, feature_3), axis=0)
feature_all = np.squeeze(feature_all)
feature_all = np.transpose(feature_all, (0, 2, 3, 1))
center_cropped_matrix = crop_center(feature_all, 128)
center_cropped_matrix = np.transpose(center_cropped_matrix, (0, 3, 1, 2))
feature_all = np.expand_dims(center_cropped_matrix,axis=4)
del center_cropped_matrix
name_all = np.concatenate((name_1,name_2,name_3),axis = 0)

name_all_decode = []
for i in name_all:
    name_all_decode.append(i.decode())

del feature_1, feature_2, feature_3, name_1, name_2, name_3,name_all  # 将两个文件夹里的云图合并
##以上就得到了全部的数据，feature_all name_all,接下来进行划分数据集
# split_id_1 = "2015060", split_id_2 = "2016090"
# feature_all = np.squeeze(feature_all)
# feature_all = np.transpose(feature_all, (0, 1, 4, 2, 3))
def split_train_valid_test(feature_all, name_all,split_id_1="2015000",split_id_2="2016150"):
    train_images_path = []  # 存储训练集的所有图片路径
    train_images_label = []  # 存储训练集图片对应索引信息
    val_images_path = []  # 存储验证集的所有图片路径
    val_images_label = []  # 存储验证集图片对应索引信息
    test_images_path = []  # 存储验证集的所有图片路径
    test_images_label = []  # 存储验证集图片对应索引信息
    for i in name_all:
        if i.split('_')[1]<split_id_1:
            train_images_label.append(int(i.split('_')[-1]))
            train_images_path.append(feature_all[name_all.index(i)])
        elif split_id_1< i.split('_')[1]<split_id_2:
            val_images_label.append(int(i.split('_')[-1]))
            val_images_path.append(feature_all[name_all.index(i)])
        else:
            test_images_label.append(int(i.split('_')[-1]))
            test_images_path.append(feature_all[name_all.index(i)])
    print("训练集数据总量: {}".format(len(train_images_label)))
    print("验证集集数据总量: {}".format(len(val_images_label)))
    print("测试集数据总量: {}".format(len(test_images_label)))
    return train_images_path, train_images_label,  val_images_path, val_images_label, test_images_path, test_images_label

data_matrix_train, data_info_train, data_matrix_valid, data_info_valid, data_matrix_test, data_info_test  = split_train_valid_test(feature_all, name_all_decode)

# def normalize(x, mu_std=None, nchannels=3):
#     if mu_std is None:
#         mu = [x[:, i, :, :].mean() for i in range(nchannels)]
#         std = [x[:, i, :, :].std() for i in range(nchannels)]
#     else:
#         mu, std = mu_std
#
#     for i in range(nchannels):
#         x[:, i, :, :] -= mu[i]
#         x[:, i, :, :] /= std[i]
#
#     if mu_std is None:
#         return x, mu, std
#     else:
#         return x

# def normalize_255(data_matrix):
#     new_data_matrix = []
#     for i in data_matrix:
#         new_data_matrix.append((i/ 255. - 0.5) / 0.5)
#     return new_data_matrix

# print("start train data normalize, processing...")
# data_matrix_train = normalize_255(data_matrix_train)
# data_matrix_valid = normalize_255(data_matrix_valid)
# data_matrix_test = normalize_255(data_matrix_test)

# data_matrix_train, train_mean, train_std = normalize(np.array(data_matrix_train))
# data_matrix_valid = normalize(np.array(data_matrix_valid), (train_mean, train_std))
# data_matrix_test = normalize(np.array(data_matrix_test), (train_mean, train_std))

if not os.path.exists(r'./Dataset_all(75079_128_128_1)_59837-9082-6160.h5'):
    with h5py.File(r'./Dataset_all(75079_128_128_1)_59837-9082-6160.h5', 'w') as f:
        f['data_train_feature'] = data_matrix_train
        f['data_train_label'] = data_info_train
        f['data_valid_feature'] = data_matrix_valid
        f['data_valid_label'] = data_info_valid
        f['data_test_feature'] = data_matrix_test
        f['data_test_label'] = data_info_test

if not os.path.exists(r'./train_dataset(59837_128_128_1).h5'):
    with h5py.File(r'./train_dataset(59837_128_128_1).h5', 'w') as f:
        f['data_train_feature'] = data_matrix_train
        f['data_train_label'] = data_info_train

if not os.path.exists(r'./val_dataset(9082_128_128_1).h5'):
    with h5py.File(r'./val_dataset(9082_128_128_1).h5', 'w') as f:
        f['data_valid_feature'] = data_matrix_valid
        f['data_valid_label'] = data_info_valid

if not os.path.exists(r'./test_dataset(6160_128_128_1).h5'):
    with h5py.File(r'./test_dataset(6160_128_128_1).h5', 'w') as f:
        f['data_test_feature'] = data_matrix_test
        f['data_test_label'] = data_info_test
