# 定义文件路径
# file_path = './Z_MAE+RMSE/RMSE_CAM_pic6_74_ep0+.txt'
file_path = 'RMSE_PAM+3D_ECA_TCN10_6pic-30kt_74_ep0+.txt'
# 初始化变量以存储最小第二个数据的行及其值
min_value_MAE = float('inf')  # 使用无穷大来初始化最小值
min_value_RMSE = float('inf')  # 使用无穷大来初始化最小值
min_line = None

# 打开文件并处理内容
with open(file_path, 'r') as file:
    # 遍历每一行
    for line in file:
        # 使用 strip() 去掉行末的换行符，并用逗号分隔每个数据项
        parts = line.strip().split(',')

        # 确保行中有至少两个数据项
        if len(parts) >= 2:
            try:
                # 获取第二个数据项并转换为浮点数（或其他适当的数据类型）
                second_value = float(parts[1].strip())

                # 检查是否是最小值
                if second_value < min_value_MAE:
                    min_value_MAE = second_value
                    min_line_MAE = line.strip()  # 保存当前行
            except ValueError:
                print(f"无效的数字数据：{parts[1]}")

        if len(parts) >= 2:
            try:
                # 获取第二个数据项并转换为浮点数（或其他适当的数据类型）
                third_value = float(parts[2].strip())

                # 检查是否是最小值
                if third_value < min_value_RMSE:
                    min_value_RMSE = third_value
                    min_line_RMSE = line.strip()  # 保存当前行
            except ValueError:
                print(f"无效的数字数据：{parts[1]}")

# 打印包含最小第二个数据的行
if min_line_MAE:
    print("MAE最小的是:")
    print(min_line_MAE)

if min_line_RMSE:
    print("RMSE最小的是:")
    print(min_line_RMSE)
else:
    print("没有找到符合条件的行")