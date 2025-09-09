#! /usr/bin/env python
# -*- coding: utf-8 -*-
# @author: Longxing Tan, tanlongxing888@163.com
# @date: 2020-01
# paper: https://arxiv.org/pdf/1706.03762.pdf
# other implementations: https://github.com/maxjcohen/transformer
#                        https://github.com/huggingface/transformers/blob/master/src/transformers/modeling_tf_bert.py
#                        https://github.com/facebookresearch/detr
#                        https://github.com/zhouhaoyi/Informer2020

import tensorflow as tf
from layers.attention_layer import *

params = {
    'n_encoder_layers': 3,
    'attention_hidden_size': 144*8,
    'num_heads': 8,
    'ffn_hidden_size': 144*8,
    'ffn_filter_size': 144*8,
    'attention_dropout': 0.1,
    'relu_dropout': 0.1,
    'layer_postprocess_dropout': 0.1,
}

class Transformer(object):
    def __init__(self):
        self.params = params
        self.encoder_embedding = DataEmbedding(d_model=params['attention_hidden_size'])
        self.encoder_stack = EncoderStack(self.params)
        self.projection = tf.keras.layers.Dense(units=1, name='final_proj')

    def get_config(self):
        return {
            'params': self.params
        }

    def __call__(self, inputs, training, predict_seq_length):
        # inputs, teacher = inputs
        teacher = None
        if isinstance(inputs, tuple):
            x, encoder_feature, decoder_feature = inputs
            encoder_feature = tf.concat([x, encoder_feature], axis=-1)
        else:
            encoder_feature = x = inputs

        memory = self.encoder(encoder_feature, mask=None, training=training)
        return memory

    def encoder(self, encoder_inputs, mask, training):
        """
        :param inputs: sequence_inputs, batch_size * sequence_length * feature_dim
        :param training:
        :return:
        """
        encoder_embedding = self.encoder_embedding(encoder_inputs)  # batch * seq * embedding_size
        return self.encoder_stack(encoder_embedding, mask, training)


class EncoderStack(tf.keras.layers.Layer):
    def __init__(self, params):
        super(EncoderStack, self).__init__()
        self.params = params
        self.layers = []

    def build(self, input_shape):
        for _ in range(self.params['n_encoder_layers']):
            attention_layer = SelfAttention(self.params['attention_hidden_size'],
                                            self.params['num_heads'],
                                            self.params['attention_dropout'])
            feed_forward_layer = FeedForwardNetwork(self.params['ffn_hidden_size'],
                                                    self.params['ffn_filter_size'],
                                                    self.params['relu_dropout'])
            ln_layer1 = LayerNormalization(epsilon=1e-6, dtype="float32")
            ln_layer2 = LayerNormalization(epsilon=1e-6, dtype="float32")

            self.layers.append([attention_layer, feed_forward_layer, ln_layer1, ln_layer2])
        super(EncoderStack, self).build(input_shape)

    def get_config(self):
        return {
            'params': self.params
        }

    def call(self, encoder_inputs, training, src_mask=None):
        x = encoder_inputs
        for n, layer in enumerate(self.layers):
            attention_layer, ffn_layer, ln_layer1, ln_layer2 = layer
            x0 = x
            x1 = attention_layer(x0)
            x1 += x0
            x1 = ln_layer1(x1)
            x2 = ffn_layer(x1, training=training)
            x2 += x1
            x = ln_layer2(x2)
        return x
