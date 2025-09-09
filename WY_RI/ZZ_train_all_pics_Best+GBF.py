import os
import pandas as pd

import numpy as np
import tensorflow as tf
from ZZ_regressor_trainer_all_pics_GBF import train_regressor,evaluate_regression_MSE,evaluate_regression_MAE
import importlib
import h5py
import random

###随机种子
seed_value = 2005
os.environ['PYTHONHASHSEED'] = str(seed_value)
os.environ['TF_DETERMINISTIC_OPS'] = '1'  # tf gpu fix seed, please `pip install tensorflow-determinism` first
os.environ['TF_CUDNN_DETERMINISTIC'] = '1'
os.environ['TF_CUDNN_USE_FRONTEND'] = '1'
os.environ['TF_USE_CUDNN_AUTOTUNE'] = '1'
random.seed(seed_value)  # 为python设置随机种子
np.random.seed(seed_value)  # 为numpy设置随机种子
tf.random.set_seed(seed_value)  # tf cpu fix seed

import os   #指定GPU=1 独立显卡
# os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
# os.environ["CUDA_VISIBLE_DEVICES"] = "1"

tf.config.set_visible_devices([], 'GPU')  # 禁用GPU，仅使用CPU


def read_h5_train(h5_path):
    with h5py.File(h5_path, 'r') as hf:
        feature = np.array(hf.get('data_train_feature'))
        name = np.array(hf.get('data_train_label'))
        return feature, name

def read_h5_val(h5_path):
    with h5py.File(h5_path, 'r') as hf:
        feature = np.array(hf.get('data_valid_feature'))
        name = np.array(hf.get('data_valid_label'))
        return feature, name

def read_h5_test(h5_path):
    with h5py.File(h5_path, 'r') as hf:
        feature = np.array(hf.get('data_test_feature'))
        name = np.array(hf.get('data_test_label'))
        return feature, name

def data_cat_3(data_ir, data_wv, data_pmw, data_Envi, mode=''):
    if mode == 'train':
        feature_ir, label = read_h5_train(data_ir)
        feature_wv, _ = read_h5_train(data_wv)
        feature_pmw, _ = read_h5_train(data_pmw)
        feature_envi, _ = read_h5_train(data_Envi)
        feature_3 = np.concatenate([feature_ir, feature_wv, feature_pmw, feature_envi], axis=-1)
        # print(feature_3)
    elif mode == 'val':
        feature_ir, label = read_h5_val(data_ir)
        feature_wv, _ = read_h5_val(data_wv)
        feature_pmw, _ = read_h5_val(data_pmw)
        feature_envi, _ = read_h5_val(data_Envi)
        feature_3 = np.concatenate([feature_ir, feature_wv, feature_pmw, feature_envi], axis=-1)
    elif mode == 'test':
        feature_ir, label = read_h5_test(data_ir)
        feature_wv, _ = read_h5_test(data_wv)
        feature_pmw, _ = read_h5_test(data_pmw)
        feature_envi, _ = read_h5_test(data_Envi)
        feature_3 = np.concatenate([feature_ir, feature_wv, feature_pmw, feature_envi], axis=-1)
    return feature_3, label

def gen_dataset(feature, label, shuffle_buffer=400,batch_size=8):
    feature = tf.data.Dataset.from_tensor_slices(feature)
    label = tf.data.Dataset.from_tensor_slices(label)
    if shuffle_buffer!= None:
        dataset = tf.data.Dataset.zip((feature, label)) \
            .shuffle(shuffle_buffer) \
            .batch(batch_size)
    else:
        dataset = tf.data.Dataset.zip((feature, label)) \
            .batch(batch_size)
    return dataset

def prepare_model_save_path(experiment_name, sub_exp_name):
    if not os.path.isdir('saved_models'):
        os.mkdir('saved_models')

    saving_folder = 'saved_models/' + experiment_name
    if not os.path.isdir(saving_folder):
        os.mkdir(saving_folder)

    model_save_path = saving_folder + '/' + sub_exp_name
    return model_save_path

def create_model_instance(model_category, model_name):
    model_class = importlib.import_module('model_library.' + model_category + 's.' + model_name).Model
    return model_class()

def create_model_by_experiment_settings_train(experiment_settings, freeze=False, load_from=''):
    model_category = 'regressor'
    model_name = 'regressor'
    regressor = create_model_instance(model_category, experiment_settings)
    if load_from:
        regressor.load_weights(load_from + '/' + model_name)
        print("{}-导入预训练模型成功".format(load_from + '/' + model_name))
    if freeze:
        for i, layer in enumerate(regressor.layers):
            if 'tcn' in layer.name:
                layer.trainable = True
            elif 'conv2d' in layer.name:
                layer.trainable = False
            elif 'batch_normalization' in layer.name:
                layer.trainable = True
            elif 'dense' in layer.name:
                layer.trainable = True
            else:
                print(i, layer.name)
    return regressor

def create_model_by_experiment_settings_test(experiment_settings, model_name, load_from=''):
    model_category = 'regressor'
    regressor = create_model_instance(model_category, experiment_settings)
    if load_from:
        regressor.load_weights(load_from + '/' + model_name)
        print("{}-导入预训练模型成功".format(load_from + '/' + model_name))
    return regressor

##3pic
# data_path_1_ir = r'D:/RI_project/data_manage/data_my/data_3pic/train_dataset(2054_3_128_128_ir).h5'
# data_path_1_wv = r'D:/RI_project/data_manage/data_my/data_3pic/train_dataset(2054_3_128_128_wv).h5'
# data_path_1_pmw = r'D:/RI_project/data_manage/data_my/data_3pic/train_dataset(2054_3_128_128_pmw).h5'
#
# data_path_2_ir = r"D:/RI_project/data_manage/data_my/data_3pic/val_dataset(366_3_128_128_ir).h5"
# data_path_2_wv = r"D:/RI_project/data_manage/data_my/data_3pic/val_dataset(366_3_128_128_wv).h5"
# data_path_2_pmw = r"D:/RI_project/data_manage/data_my/data_3pic/val_dataset(366_3_128_128_pmw).h5"
#
# data_path_3_ir = r"D:/RI_project/data_manage/data_my/data_3pic/test_dataset(281_3_128_128_ir).h5"
# data_path_3_wv = r"D:/RI_project/data_manage/data_my/data_3pic/test_dataset(281_3_128_128_wv).h5"
# data_path_3_pmw = r"D:/RI_project/data_manage/data_my/data_3pic/test_dataset(281_3_128_128_pmw).h5"

#4pic
# data_path_1_ir = r'D:/RI_project/data_manage/data_my/data_4pic/train_dataset(2026_4_128_128_ir).h5'
# data_path_1_wv = r'D:/RI_project/data_manage/data_my/data_4pic/train_dataset(2026_4_128_128_wv).h5'
# data_path_1_pmw = r'D:/RI_project/data_manage/data_my/data_4pic/train_dataset(2026_4_128_128_pmw).h5'
#
# data_path_2_ir = r"D:/RI_project/data_manage/data_my/data_4pic/val_dataset(365_4_128_128_ir).h5"
# data_path_2_wv = r"D:/RI_project/data_manage/data_my/data_4pic/val_dataset(365_4_128_128_wv).h5"
# data_path_2_pmw = r"D:/RI_project/data_manage/data_my/data_4pic/val_dataset(365_4_128_128_pmw).h5"
#
# data_path_3_ir = r"D:/RI_project/data_manage/data_my/data_4pic/test_dataset(274_4_128_128_ir).h5"
# data_path_3_wv = r"D:/RI_project/data_manage/data_my/data_4pic/test_dataset(274_4_128_128_wv).h5"
# data_path_3_pmw = r"D:/RI_project/data_manage/data_my/data_4pic/test_dataset(274_4_128_128_pmw).h5"

##5pic
# data_path_1_ir = r'D:/RI_project/data_manage/data_my/data_5pic/train_dataset(1997_5_128_128_ir).h5'
# data_path_1_wv = r'D:/RI_project/data_manage/data_my/data_5pic/train_dataset(1997_5_128_128_wv).h5'
# data_path_1_pmw = r'D:/RI_project/data_manage/data_my/data_5pic/train_dataset(1997_5_128_128_pmw).h5'
#
# data_path_2_ir = r"D:/RI_project/data_manage/data_my/data_5pic/val_dataset(364_5_128_128_ir).h5"
# data_path_2_wv = r"D:/RI_project/data_manage/data_my/data_5pic/val_dataset(364_5_128_128_wv).h5"
# data_path_2_pmw = r"D:/RI_project/data_manage/data_my/data_5pic/val_dataset(364_5_128_128_pmw).h5"
#
# data_path_3_ir = r"D:/RI_project/data_manage/data_my/data_5pic/test_dataset(267_5_128_128_ir).h5"
# data_path_3_wv = r"D:/RI_project/data_manage/data_my/data_5pic/test_dataset(267_5_128_128_wv).h5"
# data_path_3_pmw = r"D:/RI_project/data_manage/data_my/data_5pic/test_dataset(267_5_128_128_pmw).h5"

##----------------6pic
data_path_1_ir = r'D:/RI_project/data_manage/data_my/data_6pic/train_dataset(1961_6_128_128_ir).h5'
data_path_1_wv = r'D:/RI_project/data_manage/data_my/data_6pic/train_dataset(1961_6_128_128_wv).h5'
data_path_1_pmw = r'D:/RI_project/data_manage/data_my/data_6pic/train_dataset(1961_6_128_128_pmw).h5'
# data_path_1_envi4 = r'D:/RI_project/data_manage/data_my/data_6pic_35kt+GBF/matrix_4_geo/Train_dataset(1961_6_128_128_4).h5'
# data_path_1_envi5 = r'D:/RI_project/data_manage/data_my/data_6pic_35kt+GBF/matrix_5/Train_dataset(1961_6_128_128_5).h5'
# data_path_1_envi6 = r'D:/RI_project/data_manage/data_my/data_6pic_35kt+GBF/matrix_6/Train_dataset(1961_6_128_128_6).h5'
# data_path_1_envi7 = r'D:/RI_project/data_manage/data_my/data_6pic_35kt+GBF/matrix_7/Train_dataset(1961_6_128_128_7).h5'
# data_path_1_envi8 = r'D:/RI_project/data_manage/data_my/data_6pic_35kt+GBF/matrix_8/Train_dataset(1961_6_128_128_8).h5'
data_path_1_envi9 = r'D:/RI_project/data_manage/data_my/data_6pic_35kt+GBF/matrix_9/Train_dataset(1961_6_128_128_9).h5'


data_path_2_ir = r"D:/RI_project/data_manage/data_my/data_6pic/val_dataset(363_6_128_128_ir).h5"
data_path_2_wv = r"D:/RI_project/data_manage/data_my/data_6pic/val_dataset(363_6_128_128_wv).h5"
data_path_2_pmw = r"D:/RI_project/data_manage/data_my/data_6pic/val_dataset(363_6_128_128_pmw).h5"
# data_path_2_envi4 = r'D:/RI_project/data_manage/data_my/data_6pic_35kt+GBF/matrix_4_geo/Val_dataset(363_6_128_128_4).h5'
# data_path_2_envi5 = r'D:/RI_project/data_manage/data_my/data_6pic_35kt+GBF/matrix_5/Val_dataset(363_6_128_128_5).h5'
# data_path_2_envi6 = r'D:/RI_project/data_manage/data_my/data_6pic_35kt+GBF/matrix_6/Val_dataset(363_6_128_128_6).h5'
# data_path_2_envi7 = r'D:/RI_project/data_manage/data_my/data_6pic_35kt+GBF/matrix_7/Val_dataset(363_6_128_128_7).h5'
# data_path_2_envi8 = r'D:/RI_project/data_manage/data_my/data_6pic_35kt+GBF/matrix_8/Val_dataset(363_6_128_128_8).h5'
data_path_2_envi9 = r'D:/RI_project/data_manage/data_my/data_6pic_35kt+GBF/matrix_9/Val_dataset(363_6_128_128_9).h5'

data_path_3_ir = r"D:/RI_project/data_manage/data_my/data_6pic/test_dataset(258_6_128_128_ir).h5"
data_path_3_wv = r"D:/RI_project/data_manage/data_my/data_6pic/test_dataset(258_6_128_128_wv).h5"
data_path_3_pmw = r"D:/RI_project/data_manage/data_my/data_6pic/test_dataset(258_6_128_128_pmw).h5"
# data_path_3_envi4 = r'D:/RI_project/data_manage/data_my/data_6pic_35kt+GBF/matrix_4_geo/Test_dataset(258_6_128_128_4).h5'
# data_path_3_envi5 = r'D:/RI_project/data_manage/data_my/data_6pic_35kt+GBF/matrix_5/Test_dataset(258_6_128_128_5).h5'
# data_path_3_envi6 = r'D:/RI_project/data_manage/data_my/data_6pic_35kt+GBF/matrix_6/Test_dataset(258_6_128_128_6).h5'
# data_path_3_envi7 = r'D:/RI_project/data_manage/data_my/data_6pic_35kt+GBF/matrix_7/Test_dataset(258_6_128_128_7).h5'
# data_path_3_envi8 = r'D:/RI_project/data_manage/data_my/data_6pic_35kt+GBF/matrix_8/Test_dataset(258_6_128_128_8).h5'
data_path_3_envi9 = r'D:/RI_project/data_manage/data_my/data_6pic_35kt+GBF/matrix_9/Test_dataset(258_6_128_128_9).h5'


# data_path_3_ir = r"D:/RI_project/data_manage/data_my/data_6pic/test_dataset(t305_6_128_128_ir).h5"
# data_path_3_wv = r"D:/RI_project/data_manage/data_my/data_6pic/test_dataset(t305_6_128_128_wv).h5"
# data_path_3_pmw = r"D:/RI_project/data_manage/data_my/data_6pic/test_dataset(t305_6_128_128_pmw).h5"

##----------------6pic_30kt
# data_path_1_ir = r'D:/RI_project/data_manage/data_my/data_6pic_30kt/train_dataset(2904_6_128_128_ir).h5'
# data_path_1_wv = r'D:/RI_project/data_manage/data_my/data_6pic_30kt/train_dataset(2904_6_128_128_wv).h5'
# data_path_1_pmw = r'D:/RI_project/data_manage/data_my/data_6pic_30kt/train_dataset(2904_6_128_128_pmw).h5'
#
# data_path_2_ir = r"D:/RI_project/data_manage/data_my/data_6pic_30kt/val_dataset(460_6_128_128_ir).h5"
# data_path_2_wv = r"D:/RI_project/data_manage/data_my/data_6pic_30kt/val_dataset(460_6_128_128_wv).h5"
# data_path_2_pmw = r"D:/RI_project/data_manage/data_my/data_6pic_30kt/val_dataset(460_6_128_128_pmw).h5"
#
# data_path_3_ir = r"D:/RI_project/data_manage/data_my/data_6pic_30kt/test_dataset(433_6_128_128_ir).h5"
# data_path_3_wv = r"D:/RI_project/data_manage/data_my/data_6pic_30kt/test_dataset(433_6_128_128_wv).h5"
# data_path_3_pmw = r"D:/RI_project/data_manage/data_my/data_6pic_30kt/test_dataset(433_6_128_128_pmw).h5"

##----------------6pic_25kt
# data_path_1_ir = r'D:/RI_project/data_manage/data_my/data_6pic_25kt/train_dataset(4390_6_128_128_ir).h5'
# data_path_1_wv = r'D:/RI_project/data_manage/data_my/data_6pic_25kt/train_dataset(4390_6_128_128_wv).h5'
# data_path_1_pmw = r'D:/RI_project/data_manage/data_my/data_6pic_25kt/train_dataset(4390_6_128_128_pmw).h5'
#
# data_path_2_ir = r"D:/RI_project/data_manage/data_my/data_6pic_25kt/val_dataset(649_6_128_128_ir).h5"
# data_path_2_wv = r"D:/RI_project/data_manage/data_my/data_6pic_25kt/val_dataset(649_6_128_128_wv).h5"
# data_path_2_pmw = r"D:/RI_project/data_manage/data_my/data_6pic_25kt/val_dataset(649_6_128_128_pmw).h5"
#
# data_path_3_ir = r"D:/RI_project/data_manage/data_my/data_6pic_25kt/test_dataset(597_6_128_128_ir).h5"
# data_path_3_wv = r"D:/RI_project/data_manage/data_my/data_6pic_25kt/test_dataset(597_6_128_128_wv).h5"
# data_path_3_pmw = r"D:/RI_project/data_manage/data_my/data_6pic_25kt/test_dataset(597_6_128_128_pmw).h5"

##----------------7pic
# data_path_1_ir = r'D:/RI_project/data_manage/data_my/data_7pic/train_dataset(1929_7_128_128_ir).h5'
# data_path_1_wv = r'D:/RI_project/data_manage/data_my/data_7pic/train_dataset(1929_7_128_128_wv).h5'
# data_path_1_pmw = r'D:/RI_project/data_manage/data_my/data_7pic/train_dataset(1929_7_128_128_pmw).h5'
#
# data_path_2_ir = r"D:/RI_project/data_manage/data_my/data_7pic/val_dataset(361_7_128_128_ir).h5"
# data_path_2_wv = r"D:/RI_project/data_manage/data_my/data_7pic/val_dataset(361_7_128_128_wv).h5"
# data_path_2_pmw = r"D:/RI_project/data_manage/data_my/data_7pic/val_dataset(361_7_128_128_pmw).h5"
#
# data_path_3_ir = r"D:/RI_project/data_manage/data_my/data_7pic/test_dataset(251_7_128_128_ir).h5"
# data_path_3_wv = r"D:/RI_project/data_manage/data_my/data_7pic/test_dataset(251_7_128_128_wv).h5"
# data_path_3_pmw = r"D:/RI_project/data_manage/data_my/data_7pic/test_dataset(251_7_128_128_pmw).h5"

##8pic
# data_path_1_ir = r'D:/RI_project/data_manage/data_my/data_8pic/train_dataset(1889_8_128_128_ir).h5'
# data_path_1_wv = r'D:/RI_project/data_manage/data_my/data_8pic/train_dataset(1889_8_128_128_wv).h5'
# data_path_1_pmw = r'D:/RI_project/data_manage/data_my/data_8pic/train_dataset(1889_8_128_128_pmw).h5'
#
# data_path_2_ir = r"D:/RI_project/data_manage/data_my/data_8pic/val_dataset(358_8_128_128_ir).h5"
# data_path_2_wv = r"D:/RI_project/data_manage/data_my/data_8pic/val_dataset(358_8_128_128_wv).h5"
# data_path_2_pmw = r"D:/RI_project/data_manage/data_my/data_8pic/val_dataset(358_8_128_128_pmw).h5"
#
# data_path_3_ir = r"D:/RI_project/data_manage/data_my/data_8pic/test_dataset(240_8_128_128_ir).h5"
# data_path_3_wv = r"D:/RI_project/data_manage/data_my/data_8pic/test_dataset(240_8_128_128_wv).h5"
# data_path_3_pmw = r"D:/RI_project/data_manage/data_my/data_8pic/test_dataset(240_8_128_128_pmw).h5"

##9pic
# data_path_1_ir = r'D:/RI_project/data_manage/data_my/data_9pic/train_dataset(1850_9_128_128_ir).h5'
# data_path_1_wv = r'D:/RI_project/data_manage/data_my/data_9pic/train_dataset(1850_9_128_128_wv).h5'
# data_path_1_pmw = r'D:/RI_project/data_manage/data_my/data_9pic/train_dataset(1850_9_128_128_pmw).h5'
#
# data_path_2_ir = r"D:/RI_project/data_manage/data_my/data_9pic/val_dataset(352_9_128_128_ir).h5"
# data_path_2_wv = r"D:/RI_project/data_manage/data_my/data_9pic/val_dataset(352_9_128_128_wv).h5"
# data_path_2_pmw = r"D:/RI_project/data_manage/data_my/data_9pic/val_dataset(352_9_128_128_pmw).h5"
#
# data_path_3_ir = r"D:/RI_project/data_manage/data_my/data_9pic/test_dataset(230_9_128_128_ir).h5"
# data_path_3_wv = r"D:/RI_project/data_manage/data_my/data_9pic/test_dataset(230_9_128_128_wv).h5"
# data_path_3_pmw = r"D:/RI_project/data_manage/data_my/data_9pic/test_dataset(230_9_128_128_pmw).h5"

##10pic
# data_path_1_ir = r'D:/RI_project/data_manage/data_my/data_10pic/train_dataset(1798_10_128_128_ir).h5'
# data_path_1_wv = r'D:/RI_project/data_manage/data_my/data_10pic/train_dataset(1798_10_128_128_wv).h5'
# data_path_1_pmw = r'D:/RI_project/data_manage/data_my/data_10pic/train_dataset(1798_10_128_128_pmw).h5'
#
# data_path_2_ir = r"D:/RI_project/data_manage/data_my/data_10pic/val_dataset(342_10_128_128_ir).h5"
# data_path_2_wv = r"D:/RI_project/data_manage/data_my/data_10pic/val_dataset(342_10_128_128_wv).h5"
# data_path_2_pmw = r"D:/RI_project/data_manage/data_my/data_10pic/val_dataset(342_10_128_128_pmw).h5"
#
# data_path_3_ir = r"D:/RI_project/data_manage/data_my/data_10pic/test_dataset(219_10_128_128_ir).h5"
# data_path_3_wv = r"D:/RI_project/data_manage/data_my/data_10pic/test_dataset(219_10_128_128_wv).h5"
# data_path_3_pmw = r"D:/RI_project/data_manage/data_my/data_10pic/test_dataset(219_10_128_128_pmw).h5"

#all_pics
# data_path_1_ir = r'D:/RI_project/data_manage/data_my/data_8pic/train_dataset(1889_8_128_128_ir).h5'
# data_path_1_wv = r'D:/RI_project/data_manage/data_my/data_8pic/train_dataset(1889_8_128_128_wv).h5'
# data_path_1_pmw = r'D:/RI_project/data_manage/data_my/data_8pic/train_dataset(1889_8_128_128_pmw).h5'
#
# data_path_2_ir = r"D:/RI_project/data_manage/data_my/data_8pic/val_dataset(358_8_128_128_ir).h5"
# data_path_2_wv = r"D:/RI_project/data_manage/data_my/data_8pic/val_dataset(358_8_128_128_wv).h5"
# data_path_2_pmw = r"D:/RI_project/data_manage/data_my/data_8pic/val_dataset(358_8_128_128_pmw).h5"
#
# data_path_3_ir = r"D:/RI_project/data_manage/data_my/data_8pic/test_dataset(240_8_128_128_ir).h5"
# data_path_3_wv = r"D:/RI_project/data_manage/data_my/data_8pic/test_dataset(240_8_128_128_wv).h5"
# data_path_3_pmw = r"D:/RI_project/data_manage/data_my/data_8pic/test_dataset(240_8_128_128_pmw).h5"

train_feature, train_label = data_cat_3(data_path_1_ir, data_path_1_wv, data_path_1_pmw, data_path_1_envi9, mode='train')
val_feature, val_label = data_cat_3(data_path_2_ir, data_path_2_wv, data_path_2_pmw, data_path_2_envi9, mode='val')
test_feature, test_label = data_cat_3(data_path_3_ir, data_path_3_wv, data_path_3_pmw, data_path_3_envi9, mode='test')
print(len(train_label))

batch_size = 16  ###改

print("============数据读取完毕=============")
# train_ds = gen_dataset(train_feature, train_label, shuffle_buffer=len(train_label), batch_size=batch_size)##400
val_ds = gen_dataset(val_feature, val_label, shuffle_buffer=None, batch_size=batch_size)
test_ds = gen_dataset(test_feature, test_label, shuffle_buffer=None, batch_size=batch_size)

print("============数据处理完毕=============")

experiment_name = 'reproduce_CNN-TC-6pic-TCIR_GBF'  ##改存储路径的名字reproduce_Res-v2+6-10pic-TCN-7-save_best-1e-3-Maxpool-Xin-128
sub_exp_name = 'temp-seed-2005-1e-3-regressor_GBF_9'  ##改存储路径的名字
# sub_exp_settings = 'regressor_2_3_resnet_v2+1'##模型的名字res_v2_6_TCN
sub_exp_settings = 'Z_TCINet+Res+TCI+PAM+3D_ECA'  #'Z_TCINet+Res+TCI+PAM+3D_ECA' 最好
log_path = 'logs/%s/%s' % (experiment_name, sub_exp_name)


# action = 'train and val'##控制训练还是测试
action = 'evaluate'
summary_writer = tf.summary.create_file_writer(log_path)
model_save_path = prepare_model_save_path(experiment_name, sub_exp_name)
if action == 'train and val':
    print("现在开始训练和验证")
    # model = create_model_by_experiment_settings(sub_exp_settings)
    model = create_model_by_experiment_settings_train(sub_exp_settings)
    trainer_function = train_regressor
    trainer_function(model,
                     batch_size,
                     train_feature,
                     train_label,
                     val_ds,
                     summary_writer,
                     model_save_path,
                     evaluate_freq=1,
                     max_epoch=500)

elif action == 'evaluate':
    print("现在开始测试")
    # print(len(test_label))
    supported = [".index"]  # 支持的文件后缀类型
    # model_save_path = 'D:/RI_project/WY_RI/saved_models/reproduce_CNN-TC-6pic-TCIR/temp-seed-2005-1e-3-74-MAE-regressor_res_TCN_TCINet+PAM+3D_ECA_TCN10'
    model_save_path = 'D:/RI_project/WY_RI/saved_models/reproduce_CNN-TC-6pic-TCIR_GBF/temp-seed-2005-1e-3-regressor_GBF_9'

    mpth = [i.split('.index')[0] for i in os.listdir(model_save_path) if
            os.path.splitext(i)[-1] in supported]
    # for model_name in mpth:
    #     # print(model_name)
    #     if model_name == 'ep=299-t_loss=2.29-v_loss=7.53.ckpt':
    #         model = create_model_by_experiment_settings_test(sub_exp_settings, model_name, load_from=model_save_path)
    #         # model.summary()
    #         MAE_loss = evaluate_regression_MAE(model, test_ds)
    #         MSE_loss = evaluate_regression_MSE(model, test_ds)
    #         print('MAE loss:{}'.format(MAE_loss))
    #         print('RMSE loss:{}'.format(MSE_loss ** 0.5))

    for model_name in mpth:
        model = create_model_by_experiment_settings_test(sub_exp_settings, model_name, load_from=model_save_path)
        MAE_loss = evaluate_regression_MAE(model, test_ds)
        MSE_loss = evaluate_regression_MSE(model, test_ds)
        print('MAE loss:{}'.format(MAE_loss))
        print('RMSE loss:{}'.format(MSE_loss ** 0.5))
        line_to_write = ', '.join([model_name, str(MAE_loss.numpy()), str((MSE_loss**0.5).numpy())])
        with open('RMSE_GBF_9_ep0+.txt', 'a') as file:
            # 写入内容到文件，并添加换行符
            file.write(line_to_write + '\n')
