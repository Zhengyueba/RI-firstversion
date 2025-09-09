import tensorflow as tf
from tensorflow.keras import layers
from keras.layers import TimeDistributed
import WY_RI.model_library.regressors.tcn_model
import math

class Model(tf.keras.Model):
    def __init__(self):
        super().__init__()

        # batch_norm
        self.input_norm = layers.BatchNormalization()
        self.conv1_norm = layers.BatchNormalization()
        self.conv2_norm = layers.BatchNormalization()
        self.conv3_norm = layers.BatchNormalization()
        self.conv4_norm = layers.BatchNormalization()
        self.conv5_norm = layers.BatchNormalization()
        self.conv6_norm = layers.BatchNormalization()
        self.conv7_norm = layers.BatchNormalization()
        self.conv8_norm = layers.BatchNormalization()
        self.conv9_norm = layers.BatchNormalization()
        self.conv10_norm = layers.BatchNormalization()
        self.conv11_norm = layers.BatchNormalization()

        self.conv12_norm = layers.BatchNormalization()
        self.conv13_norm = layers.BatchNormalization()
        self.conv14_norm = layers.BatchNormalization()
        self.conv15_norm = layers.BatchNormalization()
        self.res1_norm = layers.BatchNormalization()
        self.res2_norm = layers.BatchNormalization()
        self.res3_norm = layers.BatchNormalization()
        self.fc1_norm = layers.BatchNormalization()
        self.fc2_norm = layers.BatchNormalization()
        self.fc3_norm = layers.BatchNormalization()

        # conv layers
        self.conv1 = layers.Conv2D(16, 4, strides=[2, 2])  # 步长为 [2, 2]，输出特征图大小会减半
        self.conv2 = layers.Conv2D(16, 4, strides=[1, 1], padding='same')  # 'same' 填充，使输出特征图大小与输入相同
        self.conv3 = layers.Conv2D(16, 4, strides=[1, 1], padding='same')

        self.res_conv_1 = layers.Conv2D(32, 3, strides=[2, 2])

        self.conv6 = layers.Conv2D(32, 3, strides=[1, 1], padding='same')
        self.conv7 = layers.Conv2D(32, 3, strides=[1, 1], padding='same')

        self.res_conv_2 = layers.Conv2D(64, 3, strides=[2, 2])

        self.conv10 = layers.Conv2D(64, 3, strides=[1, 1], padding='same')
        self.conv11 = layers.Conv2D(64, 3, strides=[1, 1], padding='same')

        self.res_conv_3 = layers.Conv2D(128, 3, strides=[2, 2])
        # self.conv12 = layers.Conv2D(64, 3, strides=[1, 1], padding='same')
        # self.conv13 = layers.Conv2D(64, 3, strides=[1, 1], padding='same')

        self.flatten = layers.Flatten()

        # isolated relu function
        self.relu = layers.ReLU()

        # regression layers
        self.fc1 = layers.Dense(64)
        # self.fc2 = layers.Dense(128)
        self.regression = layers.Dense(1, activation=None)

        # residual
        self.residual = layers.BatchNormalization()

        self.add = layers.Add()

        ##TCN
        self.regression = layers.Dense(1, activation=None)

        ##leaky_relu
        self.TCN = WY_RI.model_library.regressors.tcn_model.TCN(return_sequences=False,
                                                                nb_filters=128,
                                                                kernel_size=3,
                                                                dropout_rate=0.0,
                                                                dilations=[2 ** i for i in range(10)],
                                                                activation='relu')  #range(7)最好10.3

        self.GAP = TimeDistributed(layers.GlobalAveragePooling2D())  # 全局平均池化
        # self.avgpool = layers.GlobalAveragePooling2D()  #无TCN网络时的平均池化

        # self.Variable_C = tf.Variable(tf.ones(1), name='Channel_gamma')
        # self.Act = layers.Activation('softmax')
        self.Variable_P = tf.Variable(tf.ones(1), name='Position_gamma')
        self.SeparableConv2D_1 = layers.SeparableConv2D(kernel_size=1, filters=128 // 8, padding='same')
        self.SeparableConv2D_2 = layers.SeparableConv2D(kernel_size=1, filters=128, padding='same')

        self.GRU = tf.keras.layers.Bidirectional(tf.keras.layers.GRU(units=128))
        self.GRU_output = tf.keras.layers.Dense(units=128)
        # 空间注意力卷积
        self.SAM_Conv2D = layers.Conv2D(filters=1, kernel_size=(1, 1), strides=1, padding='same')

        # 通道注意力
        self.Dense_1 = layers.Dense(128 * 0.25)
        self.Dense_2 = layers.Dense(128 * 0.25)
        self.Dense_3 = layers.Dense(128)
        self.Dense_4 = layers.Dense(128)

        # ECA 注意力机制
        self.ECA_conv1D = layers.Conv1D(filters=1, kernel_size=4, padding='same', use_bias=False)

        self.SE_Dense_1 = layers.Dense(128 // 4)
        self.SE_Dense_2 = layers.Dense(128)

        # 3D Conv
        self.conv3D_1 = layers.Conv3D(filters=16, kernel_size=(1, 4, 4), strides=(1, 2, 2), padding='valid')
        self.conv3D_2 = layers.Conv3D(filters=32, kernel_size=(1, 3, 3), strides=(1, 2, 2), padding='valid')
        self.conv3D_3 = layers.Conv3D(filters=64, kernel_size=(1, 3, 3), strides=(1, 2, 2), padding='valid')
        self.conv3D_4 = layers.Conv3D(filters=128, kernel_size=(1, 3, 3), strides=(1, 2, 2), padding='valid')
        # self.conv3D_3 = layers.Conv3D(filters=64, kernel_size=(2, 3, 3), strides=(1, 2, 2), padding='same')
        # self.conv3D_4 = layers.Conv3D(filters=128, kernel_size=(2, 3, 3), strides=(1, 4, 4), padding='same')
        self.conv3D1_norm = layers.BatchNormalization()
        self.conv3D2_norm = layers.BatchNormalization()
        self.conv3D3_norm = layers.BatchNormalization()
        self.conv3D4_norm = layers.BatchNormalization()

    def Channel_Attention(self, x):
        """
        通道注意力
        :param x: 输入数组[b, w, h, filters]
        :return: 输出数组[b, w, h, filters]
        """
        gamma = self.Variable_C
        x_origin = x
        batch_size, H, W, Channel = x.shape
        x = tf.transpose(x, [0, 3, 1, 2])
        x1 = tf.reshape(x, (-1, Channel, H * W))
        x1_1 = tf.transpose(x1, [0, 2, 1])
        x = tf.matmul(x1_1, x1)
        x = layers.Activation('softmax')(x)
        x = tf.matmul(x1, x)
        x = tf.reshape(x, (-1, Channel, H, W))
        x = tf.transpose(x, [0, 2, 3, 1])
        x = self.add([x * gamma, x_origin])

        return x

    def Position_Attention(self, x):
        """
        位置注意力
        :param x: 输入数组[b, w, h, filters]
        :return: 输出数组[b, w, h, filters]
        """
        gamma = self.Variable_P
        x_origin = x
        batch_size, H, W, Channel = x.shape
        # x1 = layers.SeparableConv2D(kernel_size=1, filters=Channel // 8, padding='same')(x)
        # x2 = layers.SeparableConv2D(kernel_size=1, filters=Channel, padding='same')(x)
        x1 = self.SeparableConv2D_1(x)
        x2 = self.SeparableConv2D_2(x)
        x2 = tf.transpose(x2, [0, 3, 1, 2])
        x1 = tf.transpose(x1, [0, 3, 1, 2])
        x1_1 = tf.reshape(x1, (-1, Channel // 8, H * W))
        x1_2 = tf.transpose(x1_1, [0, 2, 1])
        x = tf.matmul(x1_2, x1_1)
        x = layers.Activation('softmax')(x)
        x = tf.matmul(tf.reshape(x2, (-1, Channel, H * W)), tf.transpose(x, [0, 2, 1]))
        x = tf.reshape(x, (-1, Channel, H, W))
        x = tf.transpose(x, [0, 2, 3, 1])
        x = self.add([x * gamma, x_origin])

        return x

    def channel_attenstion(self, inputs, ratio=0.25):
        '''ratio代表第一个全连接层下降通道数的倍数'''

        channel = inputs.shape[-1]  # 获取输入特征图的通道数

        # 分别对输出特征图进行全局最大池化和全局平均池化
        # [h,w,c]==>[None,c]
        x_max = layers.GlobalMaxPooling2D()(inputs)
        x_avg = layers.GlobalAveragePooling2D()(inputs)

        # [None,c]==>[1,1,c]
        x_max = layers.Reshape([1, 1, -1])(x_max)  # -1代表自动寻找通道维度的大小
        x_avg = layers.Reshape([1, 1, -1])(x_avg)  # 也可以用变量channel代替-1

        # 第一个全连接层通道数下降1/4, [1,1,c]==>[1,1,c//4]
        x_max = self.Dense_1(x_max)
        x_avg = self.Dense_2(x_avg)

        # relu激活函数
        x_max = layers.Activation('relu')(x_max)
        x_avg = layers.Activation('relu')(x_avg)

        # 第二个全连接层上升通道数, [1,1,c//4]==>[1,1,c]
        x_max = self.Dense_3(x_max)
        x_avg = self.Dense_4(x_avg)

        # 结果在相叠加 [1,1,c]+[1,1,c]==>[1,1,c]
        x = layers.Add()([x_max, x_avg])

        # 经过sigmoid归一化权重
        x = tf.nn.sigmoid(x)

        # 输入特征图和权重向量相乘，给每个通道赋予权重
        x = layers.Multiply()([inputs, x])  # [h,w,c]*[1,1,c]==>[h,w,c]

        return x

    # （2）空间注意力机制
    def Spatial_attention(self, inputs):
        # 在通道维度上做最大池化和平均池化[b,h,w,c]==>[b,h,w,1]
        # keepdims=Fale那么[b,h,w,c]==>[b,h,w]
        x_max = tf.reduce_max(inputs, axis=3, keepdims=True)  # 在通道维度求最大值
        x_avg = tf.reduce_mean(inputs, axis=3, keepdims=True)  # axis也可以为-1

        # 在通道维度上堆叠[b,h,w,2]
        x = layers.concatenate([x_max, x_avg])

        # 1*1卷积调整通道[b,h,w,1]
        x = self.SAM_Conv2D(x)

        # sigmoid函数权重归一化
        x = tf.nn.sigmoid(x)

        # 输入特征图和权重相乘
        x = layers.Multiply()([inputs, x])

        return x

    def eca_block(self, inputs, b=1, gama=2):
        # 输入特征图的通道数
        in_channel = inputs.shape[-1]

        # 根据公式计算自适应卷积核大小
        kernel_size = int(abs((math.log(in_channel, 2) + b) / gama))


        # 如果卷积核大小是偶数，就使用它
        if kernel_size % 2:
            kernel_size = kernel_size

        # 如果卷积核大小是奇数就变成偶数
        else:
            kernel_size = kernel_size + 1

        # [h,w,c]==>[None,c] 全局平均池化
        x = layers.GlobalAveragePooling2D()(inputs)

        # [None,c]==>[c,1]
        x = layers.Reshape(target_shape=(in_channel, 1))(x)

        # [c,1]==>[c,1]
        # x = layers.Conv1D(filters=1, kernel_size=kernel_size, padding='same', use_bias=False)(x)
        x = self.ECA_conv1D(x)

        # sigmoid激活
        x = tf.nn.sigmoid(x)

        # [c,1]==>[1,1,c]
        x = layers.Reshape((1, 1, in_channel))(x)

        # 结果和输入相乘
        outputs = layers.multiply([inputs, x])

        return outputs

    # se注意力机制
    def se_block(self, inputs, ratio=4):  # ratio代表第一个全连接层下降通道数的系数

        # 获取输入特征图的通道数
        in_channel = inputs.shape[-1]

        # 全局平均池化[h,w,c]==>[None,c]
        x = layers.GlobalAveragePooling2D()(inputs)

        # [None,c]==>[1,1,c]
        x = layers.Reshape(target_shape=(1, 1, in_channel))(x)

        # [1,1,c]==>[1,1,c/4]
        # x = layers.Dense(in_channel // ratio)(x)  # 全连接下降通道数
        x = self.SE_Dense_1(x)

        # relu激活
        x = tf.nn.relu(x)

        # [1,1,c/4]==>[1,1,c]
        # x = layers.Dense(in_channel)(x)  # 全连接上升通道数
        x = self.SE_Dense_2(x)

        # sigmoid激活，权重归一化
        x = tf.nn.sigmoid(x)

        # [h,w,c]*[1,1,c]==>[h,w,c]
        outputs = layers.multiply([inputs, x])  # 归一化权重和原输入特征图逐通道相乘

        return outputs

    def attention(self, images):
        batch_size, num_frames, height, width, channels = images.shape
        images_4d = tf.reshape(images, (batch_size * num_frames, height, width, channels))
        pam = self.Position_Attention(images_4d)
        # eca = self.eca_block(pam)
        # output = self.add([pam, eca])
        output = tf.reshape(pam, (batch_size, num_frames, height, width, channels))
        return output

    def attention_CAM(self, images):
        batch_size, num_frames, height, width, channels = images.shape
        images_4d = tf.reshape(images, (batch_size * num_frames, height, width, channels))
        # cam = self.Spatial_attention(images_4d)
        # cam = self.channel_attenstion(images_4d)
        # eca = self.eca_block(images_4d)
        # se = self.se_block(images_4d)
        # pam = self.Position_Attention(images_4d)
        eca = self.eca_block(images_4d)
        # sam = self.Spatial_attention(cam)
        # output = self.add([pam, eca])
        output = tf.reshape(eca, (batch_size, num_frames, height, width, channels))
        return output

    def Conv3D_CAM(self, x, training):
        x = self.conv3D_1(x)
        x = self.conv3D1_norm(x, training=training)
        x = self.relu(x)
        # print('3D1', x.shape)  #3D1 (16, 6, 36, 36, 16)

        x = self.conv3D_2(x)
        x = self.conv3D2_norm(x, training=training)
        x = self.relu(x)
        # print('3D2', x.shape)  #3D2 (16, 6, 17, 17, 32)

        x = self.conv3D_3(x)
        x = self.conv3D3_norm(x, training=training)
        x = self.relu(x)
        # print('3D3', x.shape)  #3D3 (16, 6, 8, 8, 64)  3D3 (16, 6, 9, 9, 64)

        x = self.conv3D_4(x)
        x = self.conv3D4_norm(x, training=training)
        output = self.relu(x)
        # print('3D4', x.shape)  #3D4 (16, 6, 3, 3, 128)  3D4 (16, 6, 3, 3, 128)

        # ECA注意力机制
        output = self.attention_CAM(output)

        return output

    def image_preprocessing(self, image, training):
        normalized_image = self.input_norm(image, training=training)  # 归一化处理
        return normalized_image

    def visual_layers(self, x, training):
        # 3D卷积通道
        out_3D = self.Conv3D_CAM(x, training)

        x = self.conv1(x)
        x = self.conv1_norm(x, training=training)
        x = self.relu(x)
        # print('x1:',x)  #shape=(16, 6, 36, 36, 16)

        ##第一个残差开始
        residual_1 = x

        x = self.conv2(x)
        x = self.conv2_norm(x, training=training)
        x = self.relu(x)
        x = self.conv3(x)
        x = self.conv3_norm(x, training=training)
        x = self.relu(x)

        x = self.add([x, residual_1])
        x = self.relu(x)
        # print('x2:', x)  #shape=(16, 6, 36, 36, 16)
        ##第一个残差结束

        ##第二个残差块
        x = self.res_conv_1(x)
        x = self.res1_norm(x, training=training)
        x = self.relu(x)
        # print('x3:', x)  #shape=(16, 6, 17, 17, 32)

        ##第二个残差开始
        residual_3 = x

        x = self.conv6(x)
        x = self.conv6_norm(x, training=training)
        x = self.relu(x)
        x = self.conv7(x)
        x = self.conv7_norm(x, training=training)
        x = self.relu(x)

        x = self.add([x, residual_3])
        x = self.relu(x)
        # print('x4:', x)  #shape=(16, 6, 17, 17, 32)
        ##第二个残差结束

        ##第三个残差块
        x = self.res_conv_2(x)
        x = self.res2_norm(x, training=training)
        x = self.relu(x)
        # print('x5:', x)  #shape=(16, 6, 8, 8, 64)

        ##第三个残差开始
        residual_5 = x

        x = self.conv10(x)
        x = self.conv10_norm(x, training=training)
        x = self.relu(x)
        x = self.conv11(x)
        x = self.conv11_norm(x, training=training)
        x = self.relu(x)

        x = self.add([x, residual_5])
        x = self.relu(x)
        # print('x6:', x)  #shape=(16, 6, 8, 8, 64)

        ##第三个残差结束

        ##第四个残差块
        x = self.res_conv_3(x)
        x = self.res3_norm(x, training=training)
        x = self.relu(x)
        # print('x7:', x)  #shape=(16, 6, 3, 3, 128)

        # B, T, H, W, C = x.shape
        # x = tf.reshape(x, [B, T, -1])  ##(16, 4, 1152)

        # ##第四个残差开始
        # residual_6 = x
        #
        # x = self.conv12(x)
        # x = self.conv12_norm(x, training=training)
        # x = self.relu(x)
        # x = self.conv13(x)
        # x = self.conv13_norm(x, training=training)
        # x = self.relu(x)
        #
        # x = self.add([x, residual_6])
        # x = self.relu(x)
        # ##第四个残差结束
        # print('x', x.shape)  #x (16, 8, 3, 3, 128)

        # x = self.add([x, out_3D])
        x = self.attention(x)

        # 3D和2D 的输出进行拼接
        x = self.add([x, out_3D])

        x = self.GAP(x)

        # B, T, H, W, C = x.shape
        # x = tf.reshape(x, [B, T, -1])  ##(16, 4, 1152)

        return x

    def regression_layers(self, x, training):
        x = self.fc1(x)
        x = self.fc1_norm(x, training=training)
        x = self.relu(x)
        # x = self.fc2(x)
        # x = self.fc2_norm(x, training=training)
        # x = self.relu(x)

        x = self.regression(x)
        return x

    def call(self, image, training=False):  # 总网络
        processed_image = self.image_preprocessing(image, training)  # 图像预处理
        # print('image', processed_image.shape)  #image (16, 8, 64, 64, 3)

        visual_feature = self.visual_layers(processed_image, training)  # 残差卷积层
        # print('RSE',visual_feature.shape)  #RSE (16, 8, 128)

        visual_feature = self.TCN(visual_feature)  # 时间卷积TCN
        # print('TCN',visual_feature.shape)  #TCN (16, 128)

        output = self.regression(visual_feature)  # 全连接回归层
        return output
