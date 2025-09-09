import os
import pandas as pd

import numpy as np
import tensorflow as tf
from regressor_trainer_all_pics import train_regressor,evaluate_regression_MSE,evaluate_regression_MAE
import importlib
import h5py
import random

###随机种子
seed_value=2005
os.environ['PYTHONHASHSEED'] = str(seed_value)
os.environ['TF_DETERMINISTIC_OPS'] = '1'  # tf gpu fix seed, please `pip install tensorflow-determinism` first
os.environ['TF_CUDNN_DETERMINISTIC'] = '1'
os.environ['TF_CUDNN_USE_FRONTEND'] = '1'
os.environ['TF_USE_CUDNN_AUTOTUNE'] = '1'
random.seed(seed_value)  # 为python设置随机种子
np.random.seed(seed_value)  # 为numpy设置随机种子
tf.random.set_seed(seed_value)  # tf cpu fix seed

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
# data_path_1 = r'F:\数据集\data_h5_3pic\train_dataset(2054_3_128_128_1).h5'
# data_path_2 = r"F:\数据集\data_h5_3pic\val_dataset(366_3_128_128_1).h5"
# data_path_3 = r"F:\数据集\data_h5_3pic\test_dataset(281_3_128_128_1).h5"

##4pic
# data_path_1 = r'F:\数据集\data_h5_4pic\train_dataset(2026_4_128_128_1).h5'
# data_path_2 = r"F:\数据集\data_h5_4pic\val_dataset(365_4_128_128_1).h5"
# data_path_3 = r"F:\数据集\data_h5_4pic\test_dataset(274_4_128_128_1).h5"

##5pic
# data_path_1 = r'F:\数据集\data_h5_5pic\train_dataset(1997_5_128_128_1).h5'
# data_path_2 = r"F:\数据集\data_h5_5pic\val_dataset(364_5_128_128_1).h5"
# data_path_3 = r"F:\数据集\data_h5_5pic\test_dataset(267_5_128_128_1).h5"

##6pic
# data_path_1 = r'F:\数据集\data_h5_6pic\train_dataset(1961_6_128_128_1).h5'
# data_path_2 = r"F:\数据集\data_h5_6pic\val_dataset(363_6_128_128_1).h5"
# data_path_3 = r"F:\数据集\data_h5_6pic\test_dataset(258_6_128_128_1).h5"

##7pic
# data_path_1 = r'F:\数据集\data_h5_7pic\train_dataset(1929_7_128_128_1).h5'
# data_path_2 = r"F:\数据集\data_h5_7pic\val_dataset(361_7_128_128_1).h5"
# data_path_3 = r"F:\数据集\data_h5_7pic\test_dataset(251_7_128_128_1).h5"

##8pic
data_path_1 = r'F:\数据集\data_h5_8pic\train_dataset(1889_8_128_128_1).h5'
data_path_2 = r"F:\数据集\data_h5_8pic\val_dataset(358_8_128_128_1).h5"
data_path_3 = r"F:\数据集\data_h5_8pic\test_dataset(240_8_128_128_1).h5"

##8pic
# data_path_1 = r'F:\数据集\RI_TCIR_25\data_h5_8pic\train_dataset(4092_8_201_201_1).h5'
# data_path_2 = r"F:\数据集\RI_TCIR_25\data_h5_8pic\val_dataset(704_8_201_201_1).h5"
# data_path_3 = r"F:\数据集\RI_TCIR_25\data_h5_8pic\test_dataset(461_8_201_201_1).h5"

import tensorflow_addons as tfa

# def rotate_image(image, label):
#     rotate_image = []
#     rotate_label = []
#     image = np.squeeze(image)
#     image = np.transpose(image, (0, 2, 3, 1))
#     image = tf.convert_to_tensor(image)
#     for angle in tf.range(0, 360, 360.0/4):
#         rotated_image = tfa.image.rotate(
#             image,
#             angles=angle.numpy(),
#             interpolation='BILINEAR'
#         )
#         input_image = np.transpose(rotated_image, (0, 3, 1, 2))
#         input_image = np.expand_dims(input_image, axis=4)
#         rotate_image.append(input_image)
#         rotate_label.append(label)
#     return rotate_image, rotate_label
#
train_feature, train_label = read_h5_train(data_path_1)
val_feature, val_label = read_h5_val(data_path_2)
test_feature, test_label = read_h5_test(data_path_3)

# train_rotate_feature, train_rotate_label = rotate_image(train_feature, train_label)
# del train_feature, train_label
# train_feature = []
# train_label = []
# for i in range(4):
#     for j in range(1889):
#         train_feature.append(train_rotate_feature[i][j])
#         train_label.append(train_rotate_label[i][j])
# del train_rotate_feature, train_rotate_label
# train_feature = np.asarray(train_feature)
# train_label = np.asarray(train_label)

print("============数据读取完毕=============")
batch_size = 16###改
# train_ds = gen_dataset(train_feature, train_label, shuffle_buffer=400, batch_size=batch_size)
val_ds = gen_dataset(val_feature, val_label, shuffle_buffer=None, batch_size=batch_size)
test_ds = gen_dataset(test_feature, test_label, shuffle_buffer=None, batch_size=batch_size)
print("============数据处理完毕=============")
experiment_name = 'reproduce_Res-v2+6-8pic-TCN-7-save_best-1e-3-Maxpool-Xin-128-3-train-nogen'##改存储路径的名字reproduce_Res-v2+6-TCN-10-5pic
sub_exp_name = 'temp-seed-2005' ##改存储路径的名字
sub_exp_settings = 'regressor_2_3_res_v2_6_TCN_3'#regressor_2_3_res_v2_6_TCN_3
log_path = 'logs/%s/%s' % (experiment_name, sub_exp_name)
# action = 'train and val'##控制训练还是测试
action = 'evaluate'
summary_writer = tf.summary.create_file_writer(log_path)
model_save_path = prepare_model_save_path(experiment_name, sub_exp_name)
if action == 'train and val':
    print("现在开始训练和验证")
    # model = create_model_by_experiment_settings(sub_exp_settings)
    model = create_model_by_experiment_settings_train(sub_exp_settings)
    # load_model = 'ep=24-t_loss=5.95-v_loss=6.31-best-epoch.ckpt'
    # model.load_weights(load_model)
    # print('导入预训练模型')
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
    supported = [".index"]  # 支持的文件后缀类型
    model_save_path = 'D:\WY-RI-NEW\RI_research\saved_models\\reproduce_Res-v2+6-8pic-TCN-7-save_best-1e-3-Maxpool-Xin-128-3-train-nogen\\temp-seed-2005\\1'
    mpth = [i.split('.index')[0] for i in os.listdir(model_save_path) if
            os.path.splitext(i)[-1] in supported]
    for model_name in mpth:
            print(model_name)
        # if model_name == 'ep=43-t_loss=6.26-v_loss=7.55-best-epoch.ckpt':
            model = create_model_by_experiment_settings_test(sub_exp_settings, model_name, load_from=model_save_path)
            MAE_loss = evaluate_regression_MAE(model, test_ds)
            MSE_loss = evaluate_regression_MSE(model, test_ds)
            print('MAE loss:{}'.format(MAE_loss))
            print('RMSE loss:{}'.format(MSE_loss**0.5))
