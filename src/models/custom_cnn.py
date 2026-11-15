"""
Kiến trúc Custom CNN đơn giản (phù hợp môn nhập môn).
"""

from tensorflow.keras import layers, models


def build_custom_cnn(input_shape=(128, 128, 3), num_classes=10):
    """
    Xây dựng CNN tùy chỉnh.
    Có thể điều chỉnh số filter / độ sâu tùy theo kết quả.
    """
    model = models.Sequential([
        layers.Input(shape=input_shape),

        # Block 1
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),

        # Block 2
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),

        # Block 3
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),

        # Classifier
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])

    return model


def compile_model(model, learning_rate=1e-3):
    from tensorflow.keras.optimizers import Adam
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model
