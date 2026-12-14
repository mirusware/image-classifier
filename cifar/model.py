"""VGG benzeri üç bloklu CNN."""

from tensorflow.keras import Model, layers, regularizers

BLOCKS = (48, 96, 192)
BLOCK_OUTPUTS = ("blok1", "blok2", "blok3")


def build():
    inputs = layers.Input((32, 32, 3), name="goruntu")
    # Ölçekleme modelin içinde: çıkarım sırasında ham 0-255 piksel verilir.
    x = layers.Rescaling(1 / 127.5, offset=-1, name="olcekle")(inputs)

    for index, (filters, name) in enumerate(zip(BLOCKS, BLOCK_OUTPUTS), start=1):
        for step in (1, 2):
            x = layers.Conv2D(
                filters, 3, padding="same", use_bias=False,
                kernel_regularizer=regularizers.l2(1e-4), name=f"conv{index}_{step}",
            )(x)
            x = layers.BatchNormalization(name=f"norm{index}_{step}")(x)
            x = layers.ReLU(name=name if step == 2 else f"relu{index}_{step}")(x)
        x = layers.MaxPooling2D(name=f"havuz{index}")(x)
        x = layers.Dropout(0.1 * (index + 1), name=f"seyreltme{index}")(x)

    x = layers.Flatten(name="duzlestir")(x)
    x = layers.Dense(256, use_bias=False, name="tam_bagli")(x)
    x = layers.BatchNormalization(name="norm_son")(x)
    x = layers.ReLU(name="relu_son")(x)
    x = layers.Dropout(0.4, name="seyreltme_son")(x)
    outputs = layers.Dense(10, activation="softmax", name="olasilik")(x)
    return Model(inputs, outputs, name="cifar10_cnn")
