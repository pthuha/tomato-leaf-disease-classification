"""
VGG16 Transfer Learning.
"""

from tensorflow.keras.applications import VGG16
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam


def build_vgg16_transfer(
    input_shape=(224, 224, 3),
    num_classes=10,
    freeze_backbone=True
):
    """
    Tạo model VGG16 pretrained + head mới.
    """
    base_model = VGG16(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )

    if freeze_backbone:
        for layer in base_model.layers:
            layer.trainable = False

    x = base_model.output
    x = layers.Flatten()(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation='relu')(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = models.Model(inputs=base_model.input, outputs=outputs)
    return model, base_model


def unfreeze_last_blocks(base_model, num_blocks=2):
    """
    Mở một số block cuối để fine-tune.
    VGG16 có các block: block1 ... block5
    """
    # Đơn giản: mở các layer từ một điểm nào đó
    trainable = False
    for layer in base_model.layers:
        if 'block5' in layer.name or (num_blocks >= 2 and 'block4' in layer.name):
            trainable = True
        layer.trainable = trainable


def compile_vgg16(model, learning_rate=1e-4):
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model
