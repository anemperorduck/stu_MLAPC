import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# 设置随机种子确保可复现性
tf.random.set_seed(42)
np.random.seed(42)

# 1. 数据加载与增强
def load_and_preprocess_data():
    # 加载 CIFAR-10 数据集
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    
    # 归一化处理
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    
    # 将标签转换为 one-hot 编码
    y_train = tf.keras.utils.to_categorical(y_train, 10)
    y_test = tf.keras.utils.to_categorical(y_test, 10)
    
    # 划分验证集 (90%训练, 10%验证)
    val_size = int(0.1 * len(x_train))
    x_val = x_train[:val_size]
    y_val = y_train[:val_size]
    x_train = x_train[val_size:]
    y_train = y_train[val_size:]
    
    # 数据增强配置
    train_datagen = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.2,
        fill_mode='nearest'
    )
    
    # 只对训练集应用增强
    train_datagen.fit(x_train)
    
    return (x_train, y_train), (x_val, y_val), (x_test, y_test), train_datagen

# 2. 设计专用 CNN 结构
def create_cifar10_cnn():
    model = models.Sequential()
    
    # Conv Block 1
    model.add(layers.Conv2D(64, (3, 3), padding='same', input_shape=(32, 32, 3)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.Conv2D(64, (3, 3), padding='same'))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(layers.Dropout(0.25))
    
    # Conv Block 2
    model.add(layers.Conv2D(128, (3, 3), padding='same'))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.Conv2D(128, (3, 3), padding='same'))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(layers.Dropout(0.3))
    
    # Conv Block 3
    model.add(layers.Conv2D(256, (3, 3), padding='same'))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.Conv2D(256, (3, 3), padding='same'))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(layers.Dropout(0.4))
    
    # 全连接层
    model.add(layers.Flatten())
    model.add(layers.Dense(512, kernel_regularizer=regularizers.l2(1e-4)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(10, activation='softmax'))
    
    return model

# 3. 训练与验证函数
def train_model(model, train_data, val_data, train_datagen, epochs=50, batch_size=128):
    x_train, y_train = train_data
    x_val, y_val = val_data
    
    # 编译模型
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # 回调函数
    callbacks = [
        ReduceLROnPlateau(
            monitor='val_loss', 
            factor=0.5, 
            patience=3, 
            min_lr=1e-6,
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ModelCheckpoint(
            'best_model.h5',
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        )
    ]
    
    # 训练历史
    history = model.fit(
        train_datagen.flow(x_train, y_train, batch_size=batch_size),
        steps_per_epoch=len(x_train) // batch_size,
        epochs=epochs,
        validation_data=(x_val, y_val),
        callbacks=callbacks,
        verbose=1
    )
    
    return model, history

# 4. 性能评估
def evaluate_model(model, test_data, class_names):
    x_test, y_test = test_data
    
    # 评估模型
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f'\nTest Loss: {test_loss:.4f} | Test Accuracy: {test_acc*100:.2f}%')
    
    # 预测
    y_pred = model.predict(x_test, verbose=0)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true_classes = np.argmax(y_test, axis=1)
    
    # 混淆矩阵
    cm = confusion_matrix(y_true_classes, y_pred_classes)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig('confusion_matrix_tf.png')
    plt.show()
    
    # 分类报告
    print("\nClassification Report:")
    print(classification_report(y_true_classes, y_pred_classes, target_names=class_names))
    
    return y_true_classes, y_pred_classes

# 5. 过拟合分析
def analyze_overfitting(history):
    # 绘制训练曲线
    plt.figure(figsize=(14, 5))
    
    # 损失曲线
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Training Loss', marker='o')
    plt.plot(history.history['val_loss'], label='Validation Loss', marker='o')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    # 准确率曲线
    plt.subplot(1, 2, 2)
    plt.plot(history.history['accuracy'], label='Training Accuracy', marker='o')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy', marker='o')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('training_curves_tf.png')
    plt.show()
    
    # 计算过拟合程度
    final_train_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    overfit_gap = (final_train_acc - final_val_acc) * 100
    
    print(f"\nOverfitting Analysis:")
    print(f"Final Training Accuracy: {final_train_acc*100:.2f}%")
    print(f"Final Validation Accuracy: {final_val_acc*100:.2f}%")
    print(f"Accuracy Gap (Overfitting Metric): {overfit_gap:.2f}%")
    
    if overfit_gap > 5.0:
        print("\nSignificant overfitting detected! Consider:")
        print("- Increasing dropout rates")
        print("- Adding more data augmentation")
        print("- Using stronger L2 regularization")
        print("- Reducing model complexity")
        print("- Applying early stopping with patience=5")
    else:
        print("\nNo severe overfitting detected. Model generalizes well.")

# 主程序
if __name__ == "__main__":
    # 类别名称
    class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']
    
    # 1. 加载数据
    print("Loading and preprocessing data...")
    (x_train, y_train), (x_val, y_val), (x_test, y_test), train_datagen = load_and_preprocess_data()
    
    # 2. 创建模型
    print("\nCreating CNN model...")
    model = create_cifar10_cnn()
    model.summary()
    
    # 3. 训练模型
    print("\nTraining model...")
    start_time = datetime.now()
    trained_model, history = train_model(
        model,
        (x_train, y_train),
        (x_val, y_val),
        train_datagen,
        epochs=20,
        batch_size=128
    )
    training_time = datetime.now() - start_time
    print(f"\nTraining completed in: {training_time}")
    
    # 4. 评估模型
    print("\nEvaluating model on test set...")
    y_true, y_pred = evaluate_model(trained_model, (x_test, y_test), class_names)
    
    # 5. 分析过拟合
    print("\nAnalyzing overfitting...")
    analyze_overfitting(history)
    
    # 保存最终模型
    trained_model.save('cifar10_cnn_final_tf.h5')
    print("\nModel saved as 'cifar10_cnn_final_tf.h5'")