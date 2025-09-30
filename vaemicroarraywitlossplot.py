import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
import matplotlib.pyplot as plt
import pandas as pd

# read dataset
data = pd.read_csv('sampleinput25507.csv').values

# identify mean and stddev for input
data_mean = np.mean(data, axis=0)
data_stddev = np.std(data, axis=0)

# Normalize data
data = (data - data_mean) / data_stddev
# Reshape data to remove the extra dimension
data = np.squeeze(data)

# Define VAE architecture
latent_dim = 2

# Encoder
encoder_inputs = layers.Input(shape=(data.shape[1],))
x = layers.Dense(64, activation='relu')(encoder_inputs)
z_mean = layers.Dense(latent_dim, name='z_mean')(x)
z_log_var = layers.Dense(latent_dim, name='z_log_var')(x)

# Reparameterization trick
def sampling(args):
    z_mean, z_log_var = args
    epsilon = tf.random.normal(shape=(tf.shape(z_mean)[0], latent_dim), mean=0., stddev=1.)
    return z_mean + tf.exp(0.5 * z_log_var) * epsilon

z = layers.Lambda(sampling, output_shape=(latent_dim,))([z_mean, z_log_var])

# Decoder
decoder_inputs = layers.Input(shape=(latent_dim,))
x = layers.Dense(64, activation='relu')(decoder_inputs)
decoder_outputs = layers.Dense(data.shape[1])(x)

# Define VAE model
encoder = Model(encoder_inputs, [z_mean, z_log_var, z], name='encoder')
decoder = Model(decoder_inputs, decoder_outputs, name='decoder')
vae_outputs = decoder(encoder(encoder_inputs)[2])
vae = Model(encoder_inputs, vae_outputs, name='vae')

# Define Discriminator
discriminator_inputs = layers.Input(shape=(latent_dim,))
y = layers.Dense(64, activation='relu')(discriminator_inputs)
y = layers.Dense(1, activation='sigmoid')(y)
discriminator = Model(discriminator_inputs, y, name='discriminator')

# Define VAE with adversarial loss
synthetic_latent = encoder(encoder_inputs)[2]
synthetic_data = decoder(synthetic_latent)
adversarial_outputs = discriminator(synthetic_latent)
vae_with_adversarial = Model(encoder_inputs, [synthetic_data, adversarial_outputs], name='vae_with_adversarial')

# Compile models
vae_with_adversarial.compile(optimizer='adam', loss=['mse', 'binary_crossentropy'])

# Train the VAE with adversarial loss
num_samples = data.shape[0]
# Reshape data for binary cross-entropy loss
labels = np.ones((num_samples, 1))  # Binary labels for adversarial loss

# Store loss values
loss_history = vae_with_adversarial.fit(data, [data, labels], epochs=500, batch_size=32, verbose=0)

# Plot loss
plt.plot(loss_history.history['loss'], label='Total Loss')
plt.plot(loss_history.history['decoder_loss'], label='Decoder Loss')
plt.plot(loss_history.history['discriminator_loss'], label='Discriminator Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('GSE25507')
plt.legend()
plt.show()
