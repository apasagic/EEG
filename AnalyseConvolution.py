import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# --- Generate toy 2-channel input ---
T = 64
t = np.linspace(0, 4*np.pi, T)  # longer window for oscillations
x1 = np.sin(t)                   # channel 1
x2 = np.cos(2*t)                 # channel 2 (different freq)
x = np.stack([x1, x2], axis=-1)  # shape (T, 2)
x = x[None, :, :]                # batch dim -> (1, T, C)

print("Input shape:", x.shape)

# --- Build network ---
inputs = tf.keras.Input(shape=(T, 2))

# Step 1: Depthwise Conv = slope detectors per channel
reshaped = tf.keras.layers.Reshape((T, 2, 1))(inputs)
depthwise = tf.keras.layers.DepthwiseConv2D(
    (3,1), depth_multiplier=2, padding="same", activation="relu")(reshaped)
y1 = tf.keras.layers.Reshape((T, -1))(depthwise)

# Step 2: Oscillation detectors (Conv1D over per-channel features)
y2 = tf.keras.layers.Conv1D(filters=8, kernel_size=5, padding="same", activation="relu")(y1)

# Step 3: Cross-channel feature mixing
y3 = tf.keras.layers.Conv1D(filters=4, kernel_size=3, padding="same", activation="relu")(y2)

model = tf.keras.Model(inputs, [y1, y2, y3])
y1_out, y2_out, y3_out = model.predict(x)

print("After depthwise conv:", y1_out.shape)   # (1, T, 4)   → 2 channels * depth_multiplier=2
print("After osc conv:", y2_out.shape)        # (1, T, 8)   → oscillation features
print("After mixing conv:", y3_out.shape)     # (1, T, 4)   → mixed embeddings

# --- Visualization ---
fig, axes = plt.subplots(4, 1, figsize=(12,8), sharex=True)

# Original signals
axes[0].plot(t, x1, label="ch1: sin")
axes[0].plot(t, x2, label="ch2: cos(2t)")
axes[0].set_title("Input signals")
axes[0].legend()

# Depthwise conv (slopes)
axes[1].plot(t, y1_out[0,:,0], label="ch1 slope-like feat1")
axes[1].plot(t, y1_out[0,:,1], label="ch1 slope-like feat2")
axes[1].plot(t, y1_out[0,:,2], label="ch2 slope-like feat1")
axes[1].plot(t, y1_out[0,:,3], label="ch2 slope-like feat2")
axes[1].set_title("Depthwise conv (per channel slope features)")
axes[1].legend(ncol=2)

# Oscillation features
for i in range(4):
    axes[2].plot(t, y2_out[0,:,i], label=f"osc feat {i+1}")
axes[2].set_title("Oscillation detectors (Conv1D across slope features)")
axes[2].legend(ncol=4)

# Cross-channel mixed embeddings
for i in range(4):
    axes[3].plot(t, y3_out[0,:,i], label=f"mixed feat {i+1}")
axes[3].set_title("Cross-channel feature mixing")
axes[3].legend(ncol=4)

plt.tight_layout()
plt.show()
