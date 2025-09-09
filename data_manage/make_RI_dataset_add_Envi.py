##
### 用于在RI数据集制作后，在原h5文件内的name标签里添加 lon、lat和R35_4qAVG 对应的数据

import h5py
import numpy as np
import pandas as pd

def read_h5(h5_path):
    with h5py.File(h5_path, 'r') as hf:
        feature = np.array(hf.get('data_feature'))
        name = np.array(hf.get('data_name'))
        return feature, name

def update_h5_name(h5_path, xls_path, output_h5_path):
    # 读取H5文件中的name和对应的特征（按照你原来的函数逻辑读取）
    feature, names = read_h5(h5_path)
    # 读取Excel文件内容
    df = pd.read_excel(xls_path)
    updated_names = []
    for n in names:
        # 将字节类型的字符串转换为普通字符串（去掉前面的b和引号）
        n_str = n.decode('utf-8')
        parts = n_str.split('_')
        data_set = parts[0]
        # print(type(data_set))
        id_value = parts[1]
        # print(type(id_value))
        time = parts[2]
        # print(type(time))
        # 根据data_set、ID和time去Excel文件中查找对应的行
        matched_row = df[(df['data_set'].astype(str) == data_set) &
                         (df['ID'].astype(str) == id_value) &
                         (df['time'].astype(str) == time)]
        if not matched_row.empty:
            lon = matched_row['lon'].values[0]
            lat = matched_row['lat'].values[0]
            r35_avg = matched_row['R35_4qAVG'].values[0]
            # 拼接新的名字
            new_name = f"{n_str}_{lon}_{lat}_{r35_avg}"
            updated_names.append(new_name.encode('utf-8'))
        else:
            print(f"没有找到对应 {n_str} 的数据行，跳过修改")
            updated_names.append(n)

    # # 将更新后的名字写回H5文件
    # with h5py.File(h5_path, 'r+') as hf:
    #     del hf['data_name']
    #     hf.create_dataset('data_name', data=np.array(updated_names))
    # 将更新后的名字保存到新的H5文件中
    with h5py.File(output_h5_path, 'w') as hf:
        hf.create_dataset('data_feature', data=feature)
        hf.create_dataset('data_name', data=np.array(updated_names))
        print(f"Updated {len(updated_names)} names in the h5 file.")


if __name__ == "__main__":
    h5_file_path = r'D:/RI_project/data_manage/data_my/data_6pic_25kt/TCIR-ALL_2017_(295_6_201_201_pmw).h5'
    xls_file_path = r'D:/RI_project/data_manage/TCIR-ALL_2017.xls'
    output_h5_file_path = r'D:/RI_project/data_manage/data_my/data_6pic_25kt+Envi/TCIR-ALL_2017_(295_6_201_201_pmw)_Envi.h5'
    update_h5_name(h5_file_path, xls_file_path, output_h5_file_path)
