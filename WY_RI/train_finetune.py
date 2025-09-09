import os
import pandas as pd

import numpy as np
import tensorflow as tf
from regressor_trainer import train_regressor,evaluate_regression_MSE,evaluate_regression_MAE
import importlib
import h5py
import random

###随机种子
seed_value = 2006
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
        regressor.load_weights(load_from )
        print("{}-导入预训练模型成功".format(load_from))
    if freeze:
        for i, layer in enumerate(regressor.layers):
            if 'head' in layer.name:
                layer.trainable = True
            # elif 'head' in layer.name:
            #     layer.trainable = True
            else:
                layer.trainable = False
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

##9pic
# data_path_1 = r'F:\数据集\data_h5_9pic\train_dataset(1850_9_128_128_1).h5'
# data_path_2 = r"F:\数据集\data_h5_9pic\val_dataset(352_9_128_128_1).h5"
# data_path_3 = r"F:\数据集\data_h5_9pic\test_dataset(230_9_128_128_1).h5"

##10pic
# data_path_1 = r'F:\数据集\data_h5_10pic\train_dataset(1798_10_128_128_1).h5'
# data_path_2 = r"F:\数据集\data_h5_10pic\val_dataset(342_10_128_128_1).h5"
# data_path_3 = r"F:\数据集\data_h5_10pic\test_dataset(219_10_128_128_1).h5"

##all_pics
# data_path_1 = r'F:\数据集\dataset_all_pics\train_dataset(43528_8_128_128_1).h5'
# data_path_2 = r"F:\数据集\dataset_all_pics\val_dataset(6770_8_128_128_1).h5"
# data_path_3 = r"F:\数据集\dataset_all_pics\test_dataset(4310_8_128_128_1).h5"

train_feature, train_label = read_h5_train(data_path_1)
val_feature, val_label = read_h5_val(data_path_2)
test_feature, test_label = read_h5_test(data_path_3)

print("============数据读取完毕=============")
batch_size = 16###改
train_ds = gen_dataset(train_feature, train_label, shuffle_buffer=400, batch_size=batch_size)
val_ds = gen_dataset(val_feature, val_label, shuffle_buffer=None, batch_size=batch_size)
test_ds = gen_dataset(test_feature, test_label, shuffle_buffer=None, batch_size=batch_size)
print("============数据处理完毕=============")
experiment_name = 'reproduce_Res-v2+6-8pic-TCN-7-save_best-3e-4-Maxpool-Xin-128-3-pre-18-finetune'##改存储路径的名字reproduce_Res-v2+6-10pic-TCN-7-save_best-1e-3-Maxpool-Xin-128
sub_exp_name = 'temp-seed-2006-head'  ##改存储路径的名字
# sub_exp_settings = 'regressor_2_3_resnet_v2+1'##模型的名字res_v2_6_TCN
sub_exp_settings = 'regressor_2_3_res_v2_6_TCN_3'#regressor_2_3_res_v2_6_TCN_3
log_path = 'logs/%s/%s' % (experiment_name, sub_exp_name)
# action = 'train and val'##控制训练还是测试
action = 'evaluate'
summary_writer = tf.summary.create_file_writer(log_path)
model_save_path = prepare_model_save_path(experiment_name, sub_exp_name)
if action == 'train and val':
    print("现在开始训练和验证")
    ###不导入预训练模型
    #model = create_model_by_experiment_settings_train(sub_exp_settings)
    ###导入预训练模型
    pre_model_path = r'ep=18-t_loss=6.24-v_loss=6.37.ckpt'
    model = create_model_by_experiment_settings_train(sub_exp_settings, freeze=True, load_from=pre_model_path)
    trainer_function = train_regressor
    trainer_function(model,
                    train_ds,
                    val_ds,
                    summary_writer,
                    model_save_path,
                    evaluate_freq=1,
                    max_epoch=500)

elif action == 'evaluate':
    print("现在开始测试")
    print(len(test_label))
    supported = [".index"]  # 支持的文件后缀类型
    model_save_path = 'D:\WY-RI-NEW\RI_research\saved_models\\reproduce_Res-v2+6-8pic-TCN-7-save_best-3e-4-Maxpool-Xin-128-3-pre-18-finetune\\temp-seed-2006-head\\1'
    mpth = [i.split('.index')[0] for i in os.listdir(model_save_path) if
            os.path.splitext(i)[-1] in supported]
    for model_name in mpth:
        print(model_name)
        # if model_name == 'ep=25-t_loss=7.69-v_loss=7.46.ckpt':
        model = create_model_by_experiment_settings_test(sub_exp_settings, model_name, load_from=model_save_path)
        MAE_loss = evaluate_regression_MAE(model, test_ds)
        MSE_loss = evaluate_regression_MSE(model, test_ds)
        print('MAE loss:{}'.format(MAE_loss))
        print('RMSE loss:{}'.format(MSE_loss ** 0.5))

    # 导包，如未安装，先 pip install xlwt
    # import xlwt

    # 设置Excel编码
    # file = xlwt.Workbook('encoding = utf-8')
    #
    # # 创建sheet工作表
    # sheet1 = file.add_sheet('sheet1', cell_overwrite_ok=True)

    # 先填标题
    # sheet1.write(a,b,c) 函数中参数a、b、c分别对应行数、列数、单元格内容
    # sheet1.write(0, 1, "MAE")  # 第1行第1列
    # sheet1.write(0, 2, "real_label")  # 第1行第2列

    # 循环填入数据
    # for i in range(len(pred_list_MAE)):
    #     sheet1.write(i + 1, 0, i)  # 第1列序号
    #     sheet1.write(i + 1, 1, pred_list_MAE[i])  # 第2列数量
    #     sheet1.write(i + 1, 2, real_list[i])  # 第3列误差

    # 保存Excel到.py源文件同级目录
    # file.save('temp-6.xls')