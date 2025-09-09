from PIL import Image
import numpy as np
import h5py
import matplotlib.pyplot as plt # plt 用于显示图片
import pandas as pd
import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers import Bidirectional
from tensorflow.keras.layers import LSTM
from tensorflow.python.keras.callbacks import ModelCheckpoint, TensorBoard
from tensorflow.keras.utils import *
from tensorflow.keras.optimizers import Adam
import tensorflow.keras.backend as K
from imageio import imread,imsave
def label_RI(row):
   if row['dvmax'] >= 35:
      return 1
   return 0

def cal_dvmax(row):
   vmax = row['spd']
   vmax_24 = row['vmax_24']
   dvmax = vmax_24 - vmax
   return dvmax

def add_feature(row):
    Time = 1
    T_ind = 201
    H_ind = 201
    channel = 1
    list_feature = []
    feature_self = row['feature_self']
    # feature_1 = row['feature_1']
    if type(feature_self) is float:
        # list_feature_1.append(np.NaN)
        # list_feature_1 = np.array(list_feature_1)
        return np.NaN
    else:
        feature_self = list(feature_self)
        # feature_1 = list(feature_1)
        list_feature.append([feature_self])
        list_feature = np.array(list_feature)
        list_feature = np.reshape(list_feature, (Time, T_ind, H_ind, channel))
        return list_feature


def splitFeatureTarget(df):
    feature_list_final = []
    feature_self = df[['feature_self']].values.flatten()
    id = df[['id']].values.flatten()
    Data_set = df[['Data_set']].values.flatten()
    spd = df[['spd']].values.flatten()
    Time = df[['TIME']].values.flatten()
    name = []
    for i in range(len(id)):
        pic_name = Data_set[i]+'_'+id[i]+'_'+Time[i]+'_'+str(int(spd[i]))
        name.append(pic_name)
    print("共有{}张突然增强图片".format(len(name)))
    for i in range(feature_self.shape[0]):
        feature_list_final.append(feature_self[i])
    feature_final = np.array(feature_list_final)
    feature = np.reshape(feature_final, (feature_final.shape[0], 201,201,1))
    return feature, name

def default_loader(img, crop_m):
    img_crop = []
    for i in range(0, img.shape[0]):
        a_0 = img[i]
        # image = Image.open(path).convert('RGB')#to see from PIL import image via.ZCH
        half_the_width = a_0.shape[0] / 2
        half_the_height = a_0.shape[1] / 2
        img_1 = Image.fromarray(np.uint8(a_0))
        # img_1 = Image.fromarray(a_0)
        img4 = img_1.crop(
            (
                half_the_width - crop_m/2,
                half_the_height - crop_m/2,
                half_the_width + crop_m/2,
                half_the_height + crop_m/2
            )
        )
        img_5 = np.asarray(img4)
        img_crop.append(img_5)
        # plt.imshow(img_5, cmap="gray")
        # # plt.imshow(img_5)
        # plt.axis('off')  # 不显示坐标轴
        # plt.show()
    # img_crop = np.array(img_crop)
    return img_crop

def read_h5(h5_path):
    data_info = pd.read_hdf(h5_path, key="info", mode='r')
    with h5py.File(h5_path, 'r') as hf:
        data_matrix = hf['matrix'][:]

    if np.isnan(data_matrix).any():
        print("contains nan, processing...")
        np.nan_to_num(data_matrix, copy=False)

    if (data_matrix > 1000).any():
        print("contains > 1000, processing...")
        data_matrix[data_matrix > 1000] = 0

    return data_info, data_matrix


def split_train_valid(data_matrix, data_info, split_id="2015000"):
    data_info_train = data_info[data_info.ID < split_id]
    data_matrix_train = data_matrix[data_info_train.index]
    data_info_train.index = range(data_info_train.shape[0])

    data_info_valid = data_info[data_info.ID >= split_id]
    data_matrix_valid = data_matrix[data_info_valid.index]
    data_info_valid.index = range(data_info_valid.shape[0])

    return data_matrix_train, data_info_train, data_matrix_valid, data_info_valid

def transfer_type(matrix):
    new_matrix = []
    print(matrix.shape[0])
    for i in range(matrix.shape[0]):
        new_matrix.append(matrix[i])
    return new_matrix

def make_feature(data_matrix, data_info):
    typhoon_dict = {}
    ##一通道
    img = data_matrix[:, :, :, 0]  # 0是红外 1是水汽 3是微波
    img_3 = transfer_type(img)
    ##转换成3通道
    # img0 = data_matrix[:, :, :, 0]
    # img1 = data_matrix[:, :, :, 1]
    # img3 = data_matrix[:, :, :, 3]
    # img_3 = np.stack((img0, img1, img3), axis = 3)
    # img_3 = transfer_type(img_3)
    ##切割
    # img = data_matrix[:, :, :, 1]
    # img_crop = default_loader(img, 64)
    # img_3 = np.stack((img_crop, img_crop, img_crop), axis=3)
    # img_3 = transfer_type(img_3)
    # ==============测试图片是否分割对了==========
    # img_test = img_crop[:, :, :, 0]
    # for i in range(0, img_test.shape[0]):
    #     plt.imshow(img_test[i])
    #     # plt.imshow(img_5)
    #     plt.axis('off')  # 不显示坐标轴
    #     plt.show()
    typhoon_dict["Data_set"] = data_info["data_set"]
    typhoon_dict["TIME"] = data_info["time"]
    typhoon_dict["id"] = data_info["ID"]
    typhoon_dict["spd"] = data_info["Vmax"]
    typhoon_dict["jpg"] = img_3
    Data = pd.DataFrame()
    varlist = list(typhoon_dict)
    for key in varlist:
        value = typhoon_dict[key][:]
        Data[key] = value
    Data['vmax_24'] = Data.groupby(['id']).spd.shift(-8)
    Data['dvmax'] = Data.apply(lambda row: cal_dvmax(row), axis=1).fillna(-999)
    Data['jpg'] = Data.jpg.fillna(0)
    Data = Data[Data.dvmax != -999]
    Data = Data.reset_index()
    Data = Data.drop(['index'], 1)
    Data['feature_self'] = Data.groupby(['id']).jpg.shift(0)
    # Data['feature_1'] = Data.groupby(['id']).jpg.shift(+1)
    Data['feature'] = Data.apply(lambda row: add_feature(row), axis=1).fillna('-999')
    Data['RI'] = Data.apply(lambda row: label_RI(row), axis=1)
    Data = Data[Data.feature != '-999']
    Data = Data.reset_index()
    Data = Data.drop(['index'], 1)
    Data = Data[Data.RI == 1]
    Data = Data.reset_index()
    Data = Data.drop(['index'], 1)
    feature, name = splitFeatureTarget(Data)
    feature = feature.squeeze(3)  #注释160.167.170行之后，保存全部图片，否则保存突然增强
    ### 转图片保存
    # for i in range(0, feature.shape[0]):
    #     output_path1 = 'F:/taiwan/data/TCIR-ALL_2017/IR1/Z_RI/' + name[i] + '.jpg' #IR1 IR3 PMW ALL RI
    #     im = np.floor(feature[i])
    #     im[np.isnan(im)] = 0
    #     im = im[np.newaxis, :]
    #     im = im.transpose(1, 2, 0)  # .astype
    #     np.transpose(im)
    #     # im = Image.fromarray(im)
    #     # im.show()
    #     imsave(output_path1, im)
    return feature, name

def main(pathsave):
    data_info_test, data_matrix_test = read_h5(pathsave)     # 分别读取三个文件里的云图
    data_feature, data_name = make_feature(data_matrix_test, data_info_test)
    data_name_encode = []
    for i in data_name:
        data_name_encode.append(i.encode())
    data_name_encode = np.array(data_name_encode)
    del data_matrix_test, data_info_test
    # if not os.path.exists(r'./TCIR-CPAC_IO_SH_(154_201_201_ir).h5'):
    #     with h5py.File(r'./TCIR-CPAC_IO_SH_(154_201_201_ir).h5','w') as f:
    #         f['data_feature'] =data_feature
    #         f['data_name'] = data_name_encode
    return data_feature, data_name_encode


# 工作文件夹路径【即相对路径位置】
import os
data_path_1 = r"F:/taiwan/TCIR-ATLN_EPAC_WPAC.h5/TCIR-ATLN_EPAC_WPAC.h5"
data_path_2 = r"F:/taiwan/TCIR-CPAC_IO_SH.h5/TCIR-CPAC_IO_SH.h5"
data_path_3 = r'F:/taiwan/TCIR-ALL_2017.h5/TCIR-ALL_2017.h5'
data_feature,data_name = main(data_path_2)
print("处理完毕")


