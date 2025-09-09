import tensorflow as tf
from collections import defaultdict
import tensorflow_addons as tfa
import numpy as np
import random
import pandas as pd

def crop_center(matrix, crop_width):
    total_width = matrix.shape[2]
    start = total_width // 2 - crop_width // 2
    end = start + crop_width
    return matrix[:, :, start:end, start:end, :]

def random_rotate(images):
    batch_size, num_frames, height, width, channels = images.shape
    # 生成每张图像的随机旋转角度
    rotate_angles = tf.random.uniform(
        [batch_size * num_frames],  # 每张图像的角度
        minval=0,
        maxval=360,
        seed=2005
    )
    # 将5D张量重塑为4D张量
    images_4d = tf.reshape(images, (batch_size * num_frames, height, width, channels))

    # 对每张图像应用旋转
    rotated_images_4d = tfa.image.rotate(
        images_4d,
        angles=rotate_angles,
        interpolation='BILINEAR'
    )
    # 将旋转后的4D张量重塑回5D张量
    rotated_images = tf.reshape(rotated_images_4d, (batch_size, num_frames, height, width, channels))
    return rotated_images

def rotation_blending(model, blending_num, image, lon, lat):     ### 6/添加标签lon
    batch_size, num_frames, height, width, channels = image.shape
    images_4d = tf.reshape(image, (batch_size * num_frames, height, width, channels))

    # Convert to float32
    images_4d = tf.cast(images_4d, tf.float32)
    results = []
    for angle in tf.range(0, 360, 360.0/blending_num):
        rotated_image_4d = tfa.image.rotate(
            images_4d,
            angles=angle.numpy(),
            interpolation='BILINEAR'
        )
        rotated_image = tf.reshape(rotated_image_4d, (batch_size, num_frames, height, width, channels))
        input_image = crop_center(rotated_image, 74)  #验证和测试图像尺寸
        results.append(model(input_image, lon, lat, training=False))   ### 6/添加标签lon
    return tf.reduce_mean(results, 0)


def evaluate_regression_MSE(model, dataset, blending_num=10):
    MSE = tf.keras.losses.MeanSquaredError()
    avg_loss = tf.keras.metrics.Mean(dtype=tf.float32)
    for batch_index, (image, label, lon, lat, R35) in dataset.enumerate():
        pred = rotation_blending(model, blending_num, image, lon, lat)   ### 7/添加标签lon
        loss = MSE(label, pred)
        avg_loss.update_state(loss)
    return avg_loss.result()

def evaluate_regression_MAE(model, dataset, blending_num=10):
    MAE = tf.keras.losses.MeanAbsoluteError()
    avg_loss = tf.keras.metrics.Mean(dtype=tf.float32)
    for batch_index, (image, label, lon, lat, R35) in dataset.enumerate():
        pred = rotation_blending(model, blending_num, image, lon, lat)    ### 8/添加标签lon, 9-->训练py-366
        loss = MAE(label, pred)
        # print(label,pred)
        avg_loss.update_state(loss)
        # print(avg_loss)
    return avg_loss.result()


def image_rotate_and_crop(image, crop_width=74):  #训练图像尺寸
    image = random_rotate(image) #训练集旋转
    cropped_image = crop_center(image, crop_width)
    return cropped_image

def get_batch(indices, train_images, train_categories, train_lon, train_lat):   ### 4/添加标签lon
    shapes_as_categories = np.array([train_categories[i] for i in indices])
    images = np.array([train_images[i] for i in indices])

    ### 添加标签lon
    # for i in indices:
    #     print("i",i)
    #     print("train_categories[i]", train_categories[i])
    #     print("train_lon[i]", train_lon[i])
    lon = np.array([train_lon[i] for i in indices])
    lat = np.array([train_lat[i] for i in indices])    ### 4/添加标签lon

    return images.astype('float32'), shapes_as_categories.astype('float32'), lon.astype('float32'), lat.astype('float32')    ### 4/添加标签lon

def train_regressor(
    regressor,
    batch_size,
    train_feature,
    train_label,
    train_lon,
    train_lat,     ### 5/添加标签lon, 6-->36
    val_ds,
    summary_writer,
    saving_path,
    evaluate_freq,
    max_epoch,
    early_stop_tolerance=None,
    overfit_tolerance=None,
    loss_function='MAE'
):
    R_optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)  #学习率
    if loss_function == 'MSE':
        loss = tf.keras.losses.MeanSquaredError()
    elif loss_function == 'MAE':
        loss = tf.keras.losses.MeanAbsoluteError()
    avg_losses = defaultdict(lambda: tf.keras.metrics.Mean(dtype=tf.float32))
####按批次提取训练集
    indices = list(range(train_feature.shape[0]))
    random.shuffle(indices)
    total_batch = train_feature.shape[0] // batch_size

    @tf.function
    def train_step(image, label, lon, lat):  ### 1/添加标签lon
        with tf.GradientTape() as tape:
            pred_label = regressor(image, lon, lat, training=True)  ### 2/添加标签lon, 3-->141
            regressor_loss = loss(label, pred_label)

        R_gradients = tape.gradient(regressor_loss, regressor.trainable_variables)
        R_optimizer.apply_gradients(zip(R_gradients, regressor.trainable_variables))

        avg_losses['Regressor: %s_loss'%loss_function].update_state(regressor_loss)
        return

###保存初始化模型
    regressor.save_weights(saving_path + '/regressor-initializer', save_format='tf')
    # use stack to keep track on validation loss and help early stopping
    valid_loss_stack = []
    for epoch_index in range(max_epoch):
        print('Executing epoch #%d' % epoch_index)
        for i in range(total_batch):
            # print("i",i)
            batch_indices = indices[batch_size * i: batch_size * (i + 1)]
            image, label, lon, lat = get_batch(batch_indices, train_feature, train_label, train_lon, train_lat)  ### 3/添加标签lon, 4-->81
            preprocessed_image = image_rotate_and_crop(image)
            train_step(preprocessed_image, label, lon, lat)     ### 5/添加标签lon, 5-->94

        train_loss = avg_losses['Regressor: %s_loss'%loss_function].result()
        print(train_loss)
        t_loss = format(train_loss.numpy(), '.2f')
        for loss_name, avg_loss in avg_losses.items():
            with summary_writer.as_default():
                tf.summary.scalar(loss_name, avg_loss.result(), step=epoch_index+1)
            avg_loss.reset_states()

        if (epoch_index+1) % evaluate_freq == 0:
            print('Completed %d epochs, do some evaluation' % (epoch_index+1))
            # calculate blending loss
            # for phase in ['train', 'valid']:
            if loss_function == 'MSE':
                blending_loss = evaluate_regression_MSE(regressor, val_ds, blending_num=10)
            elif loss_function == 'MAE':
                blending_loss = evaluate_regression_MAE(regressor,val_ds,  blending_num=10)
            with summary_writer.as_default():
                tf.summary.scalar('[' + 'val' + '] regressor: blending_loss', blending_loss, step=epoch_index+1)

            valid_loss = blending_loss
            val_loss = format(valid_loss.numpy(),'.2f')
            print(val_loss)
            # save the best regressor and check for early stopping
            while valid_loss_stack and valid_loss_stack[-1] >= valid_loss:
                valid_loss_stack.pop()
            if not valid_loss_stack:
                regressor.save_weights(
                    saving_path + "/ep={}-t_loss={}-v_loss={}-best-epoch.ckpt".format(epoch_index + 1,t_loss,  val_loss), save_format='tf')
                # regressor.save_weights(saving_path + '/regressor-ep{}-mae{}'.format(epoch_index + 1, val_loss), save_format='tf')
                print('Get the best validation performance so far! Saving the model.')
                print('The best model step is %d' % (epoch_index + 1))
                best_epoch = epoch_index
            elif early_stop_tolerance and len(valid_loss_stack) > early_stop_tolerance:
                print('Exceed the early stop tolerance, training procedure will end!')
                break
            elif overfit_tolerance and (valid_loss - train_loss) >= overfit_tolerance:
                print('Exceed the orverfit tolerance, training procedure will end!')
                # since valid loss is using blending, if train loss can beat valid loss,
                # that probably means regressor is already overfitting.
                break
            elif (epoch_index-best_epoch)>300:
                print('Model does not decrease for 300 epoch, Exceed the early stop tolerance, training procedure will end!')
                break
            else:
                regressor.save_weights(
                    saving_path + "/ep={}-t_loss={}-v_loss={}.ckpt".format(epoch_index + 1, t_loss, val_loss),
                    save_format='tf')

            valid_loss_stack.append(valid_loss)
