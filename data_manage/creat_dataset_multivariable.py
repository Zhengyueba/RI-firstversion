# import tensorflow as tf

###  GBF 师兄制作环境因子的代码
import h5py
import pandas as pd
# import numpy as np
# import tables
import argparse
import urllib
import os
import tarfile
from tqdm import tqdm
# import netCDF4 as nc
import netCDF4 as nc
# import netCDF4
import numpy as np
import numpy.ma as ma
# from PIL import Image
# import matplotlib.pyplot as plt
import os
from os import path
from get_csvf import get_csv_lat, get_csv_lon, get_csv_time,get_csv_time1,get_csv_time2
import gc
def read_h5(h5_path):
    data_info = pd.read_hdf(h5_path, key="info", mode='r')
    with h5py.File(h5_path, 'r') as hf:
        data_matrix = hf['matrix'][:]

    # if np.isnan(data_matrix).any():
    #     print("contains nan, processing...")
    #     np.nan_to_num(data_matrix, copy=False)
    #
    # if (data_matrix > 1000).any():
    #     print("contains > 1000, processing...")
    #     data_matrix[data_matrix > 1000] = 0

    return data_matrix,data_info

def read_nc_geo_z(nc_path):
    data = nc.Dataset(nc_path)
    nc_geo = data.variables['z'][:]
    return nc_geo

def read_nc_geo_r(nc_path):
    data = nc.Dataset(nc_path)
    nc_rh = data.variables['r'][:]
    return nc_rh

def read_nc_geo_vo(nc_path):
    data = nc.Dataset(nc_path)
    nc_vo = data.variables['vo'][:]
    return nc_vo

def read_nc_uu(nc_path):
    data = nc.Dataset(nc_path)
    nc_uu = data.variables['u'][:]
    return nc_uu

def read_nc_uv(nc_path):
    data = nc.Dataset(nc_path)
    nc_uv = data.variables['v'][:]
    return nc_uv

def read_nc_sst(nc_path):
    data = nc.Dataset(nc_path)
    nc_sst = data.variables['sst'][:]
    return nc_sst

def read_nc_t(nc_path):
    data = nc.Dataset(nc_path)
    nc_t = data.variables['t'][:]
    return nc_t

def main():
    parser = argparse.ArgumentParser()
    _ = parser.add_argument("--data_dir", default=r"H:\taiwan_dataset\TCIR-ATLN_EPAC_WPAC.h5", help="directory to save data, defaults to current directory")
    # _ = parser.add_argument("--data_dir", default=r"G:\GBF\GBF_scientific",
                            # help="directory to save data, defaults to current directory")
    args = parser.parse_args()
    # nc_path = r'G:\GBF_2017_test_nc\geoph'
    print("Reading h5...")
    # G:\GBF\GBF_scientific\multivategbf6_valid.h5
    ##修改h5路径
    data_matrix_test,data_info_test = read_h5(os.path.join(args.data_dir, 'TCIR-ALL_2017.h5'))
    # data_matrix_test,data_info_test = read_h5(os.path.join(args.data_dir, 'multivategbf6_valid32.h5'))
    print(data_matrix_test.shape)
    # #只针对训练集重复的
    # data_path = r"C:\Users\Administrator\Documents\Tencent Files\794033048\FileRecv\wrongcsv.csv"
    # for i in range(70):
    #     # time1 = get_csv_time1(data_path)
    #     time2 = get_csv_time2(data_path)
    #     # time1 = time1[i]
    #     time2 = time2[i]
    #     # data_time1 = data_matrix_test[time1, :, :, :]
    #     data_matrix_test = np.delete(data_matrix_test,time2,axis=0)
    #     data_info_test = data_info_test.drop(time2,axis=0,inplace = False)
    #     data_info_test = data_info_test.reset_index(drop=True)

                  # data_matrix_test = np.delete(data_matrix_test, 1, axis=0)
                 # data_info_test = data_info_test.drop(1, axis=0, inplace=False)
                    # data_info_test = data_info_test.reset_index(drop=True)

    data_time = data_info_test['time']  ##时间对应
    data_lon = data_info_test['lon']
    data_lat = data_info_test['lat']
# ##释放内存
#     del data_info_test
#     gc.collect()

    b = []
    c = []
    d = []
    e = []
    x = []
    z = []
    for j in range(len(data_time)):
        data_time_list = data_time[j]
        data_lon_list = str(data_lon[j])
        data_lat_list = str(data_lat[j])
        full_name = 'geoph'+'_'+data_time_list+'_'+data_lon_list+'_'+data_lat_list+'.nc'
        ##训练集和验证集和测试集修改
        fullpath = path.join(r'G:\GBF_2017_test_nc\geoph', full_name)
        # fullpath = path.join(r'G:\GBF_2017_test_nc\geoph', full_name)
        a = read_nc_geo_z(fullpath)
        a = a / 10
        gfg = ma.getdata(a)
        gfg = gfg.astype(np.float32)   ##由于训练集
        result = gfg[0][114:315, 114:315]
        result1 = np.expand_dims(result, 0)
        # result2 = np.expand_dims(result1,0)
        b.append(result1)
    data_hstack = np.vstack(b)
    data_hstack = np.expand_dims(data_hstack, 3)
    print('Reading nc_geo done')

    for k in range(len(data_time)):
        data_time_list = data_time[k]
        data_lon_list = str(data_lon[k])
        data_lat_list = str(data_lat[k])
        full_name = 'rehum'+'_'+'600pa'+'_'+data_time_list+'_'+data_lon_list+'_'+data_lat_list+'.nc'
        fullpath = path.join(r'G:\GBF_2017_test_nc\rehum_600pa', full_name)
        aa = read_nc_geo_r(fullpath)
        gfga = ma.getdata(aa)
        gfga = gfga.astype(np.float32)   ##训练集太大了
        resulta = gfga[0][114:315, 114:315]
        result1a = np.expand_dims(resulta, 0)
        # result2 = np.expand_dims(result1,0)
        c.append(result1a)
    # #一个一个拼
    # data_hstack = np.vstack(c)
    # data_hstack = np.expand_dims(data_hstack, 3)
    data_hstacka = np.vstack(c)
    data_hstacka = np.expand_dims(data_hstacka, 3)
    print('Reading nc_rh done')

    for l in range(len(data_time)):
        data_time_list = data_time[l]
        data_lon_list = str(data_lon[l])
        data_lat_list = str(data_lat[l])
        full_name = 'revo'+'_'+'500pa'+'_'+data_time_list+'_'+data_lon_list+'_'+data_lat_list+'.nc'
        fullpath = path.join(r'G:\GBF_2017_test_nc\revo_500pa', full_name)
        ab = read_nc_geo_vo(fullpath)
        gfgb = ma.getdata(ab)
        gfgb = gfgb.astype(np.float32)  ##训练集太大了
        resultb = gfgb[0][114:315, 114:315]
        result1b = np.expand_dims(resultb, 0)
        # result2 = np.expand_dims(result1,0)
        d.append(result1b)
    # # ##一个一个拼
    # data_hstack = np.vstack(d)
    # data_hstack = np.expand_dims(data_hstack, 3)
    data_hstackb = np.vstack(d)
    data_hstackb = np.expand_dims(data_hstackb, 3)
    print('Reading nc_rv done')
    #
    #
    for h in range(len(data_time)):
        data_time_list = data_time[h]
        data_lon_list = str(data_lon[h])
        data_lat_list = str(data_lat[h])
        full_nameu = 'uf'+'_'+'200and850pa'+data_time_list+'_'+data_lon_list+'_'+data_lat_list+'.nc'
        fullpathu = path.join(r'I:\GBF_2017_test_nc\uf_200and850pa', full_nameu)
        full_namev = 'vf'+'_'+'200and850pa'+data_time_list+'_'+data_lon_list+'_'+data_lat_list+'.nc'
        fullpathv = path.join(r'I:\GBF_2017_test_nc\vf_200and850pa', full_namev)
        data_uu = read_nc_uu(fullpathu)
        data_uv = read_nc_uv(fullpathv)
        gfgu = ma.getdata(data_uu)
        gfgu = gfgu.astype(np.float32)
        u200 = gfgu[:, 0, :, :]
        u850 = gfgu[:, 1, :, :]
        u1 = u850 - u200
        u = u1 ** 2
        gfgv = ma.getdata(data_uv)
        gfgv = gfgv.astype(np.float32)
        v200 = gfgv[:, 0, :, :]
        v850 = gfgv[:, 1, :, :]
        v1 = v850 - v200
        v = v1 ** 2
        uv = u + v
        resultuv = np.sqrt(uv)
        resultc = resultuv[0][114:315, 114:315]
        result1c = np.expand_dims(resultc, 0)
        e.append(result1c)
    # # # ##一个一个拼
    # data_hstack = np.vstack(e)
    # data_hstack = np.expand_dims(data_hstack, 3)
    data_hstackc = np.vstack(e)
    data_hstackc = np.expand_dims(data_hstackc, 3)
    print('Reading nc_uv done')
    #
    for g in range(len(data_time)):
        data_time_list = data_time[g]
        data_lon_list = str(data_lon[g])
        data_lat_list = str(data_lat[g])
        full_named = 'sst' + '_' + data_time_list + '_' + data_lon_list + '_' + data_lat_list + '.nc'
        fullpathd = path.join(r'I:\GBF_2017_test_nc\sst', full_named)
        ad = read_nc_sst(fullpathd)
        gfgd = ma.getdata(ad)
        gfgd = gfgd.astype(np.float32)
        resultd = gfgd[0][114:315, 114:315]
        result1d = np.expand_dims(resultd, 0)
        # result2 = np.expand_dims(result1,0)
        x.append(result1d)
    # # # # ##一个一个拼
    # data_hstack = np.vstack(x)
    # data_hstack = np.expand_dims(data_hstack, 3)
    data_hstackd = np.vstack(x)
    data_hstackd = np.expand_dims(data_hstackd, 3)
    print('Reading nc_sst done')
    # #
    for f in range(len(data_time)):
        data_time_list = data_time[f]
        data_lon_list = str(data_lon[f])
        data_lat_list = str(data_lat[f])
        full_namee = 'temper' + '_' + '500pa' + '_' + data_time_list + '_' + data_lon_list + '_' + data_lat_list + '.nc'
        fullpathe = path.join(r'I:\GBF_2017_test_nc\temper_500pa', full_namee)
        ae = read_nc_t(fullpathe)
        gfge = ma.getdata(ae)
        gfge = gfge.astype(np.float32)
        gfge = gfge - 273.15
        resulte = gfge[0][114:315, 114:315]
        result1e = np.expand_dims(resulte, 0)
        # result2 = np.expand_dims(result1,0)
        z.append(result1e)
    # # # # ##一个一个拼
    # data_hstack = np.vstack(z)
    # data_hstack = np.expand_dims(data_hstack, 3)
    data_hstacke = np.vstack(z)
    data_hstacke = np.expand_dims(data_hstacke, 3)
    print('Reading nc_temparature done')

#释放内存
    # del data_time, data_lon, data_lat, c
    # gc.collect()

    print("concat")
    data_result1 = np.concatenate((data_matrix_test,data_hstack), axis=3)
    data_result2 = np.concatenate((data_result1, data_hstacka), axis=3)
    data_result3 = np.concatenate((data_result2, data_hstackb), axis=3)
    data_result4 = np.concatenate((data_result3, data_hstackc), axis=3)
    data_result5 = np.concatenate((data_result4, data_hstackd), axis=3)
    data_result = np.concatenate((data_result5, data_hstacke), axis=3)

#修改一个个拼接
    print(data_result.shape)
    print('write h5')
    # f = h5py.File('multivate.h5','w')

##释放内存
    f = pd.HDFStore(r'G:\GBF\GBF_scientific\multivategbf6_test36.h5','w')
    f['info'] = data_info_test
    f.close()
    f = h5py.File(r'G:\GBF\GBF_scientific\multivategbf6_test36.h5','a')
#修改一个个拼接
    f['matrix'] = data_result
    f.close()
    print('done')
    # data_info_test = read_h5(os.path.join(args.data_dir, 'TCIR-ATLN_EPAC_WPAC.h5'))

    ##merge
    # print("merging")
    # data_matrix = np.concatenate((data_matrix_1, data_matrix_2), axis=0)
    # data_info = pd.concat([data_info_1, data_info_2])
    # data_info.index = range(data_info.shape[0])
    # del data_info_1, data_matrix_1, data_info_2, data_matrix_2
    #
    # # split
    # print("Splitting train and valid...")
    # data_matrix_train, data_info_train, data_matrix_valid, data_info_valid = split_train_valid(data_matrix, data_info)
    # del data_matrix, data_info
    #
    # # normalize
    # print("Normalizing...")
    # data_matrix_train, train_mean, train_std = normalize(data_matrix_train)
    # data_matrix_valid = normalize(data_matrix_valid, (train_mean, train_std))
    # data_matrix_test = normalize(data_matrix_test, (train_mean, train_std))
    #
    # # group
    # print("Grouping by ID...")
    # data_matrix_train, data_info_train = group_by_id(data_matrix_train, data_info_train)
    # data_matrix_valid, data_info_valid = group_by_id(data_matrix_valid, data_info_valid)
    # data_matrix_test, data_info_test = group_by_id(data_matrix_test, data_info_test)
    #
    # # write
    # print("Wrtie to tfrecords...")
    # write_tfrecord(data_matrix_train, data_info_train, os.path.join(args.data_dir, 'TCIR-ALL.tfrecord.train'))
    # write_tfrecord(data_matrix_valid, data_info_valid, os.path.join(args.data_dir, 'TCIR-ALL.tfrecord.valid'))
    # write_tfrecord(data_matrix_test, data_info_test, os.path.join(args.data_dir, 'TCIR-ALL.tfrecord.test'))


if __name__ == '__main__':
    main()