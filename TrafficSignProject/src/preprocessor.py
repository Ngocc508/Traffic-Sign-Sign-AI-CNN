import tensorflow as tf
import numpy as np

def preprocess_image(pil_image):
    img_array = np.array(pil_image, dtype=np.float32)
    
    img_tensor = tf.image.resize(img_array, [64, 64], method='nearest')
    
    img_tensor = tf.expand_dims(img_tensor, axis=0)
    
    return img_tensor.numpy()