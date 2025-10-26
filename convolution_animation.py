import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.signal import correlate2d

# 1. Create the signal to have a rise-fall-fall-rise pattern
signal = np.zeros(100)
signal[20:30] = np.linspace(0, 1, 10)   # Rise
signal[30:40] = np.linspace(1, 0, 10)   # Fall
signal[40:50] = np.linspace(0, -1, 10)  # Fall
signal[50:60] = np.linspace(-1, 0, 10)  # Rise

# 2. Define the filters
rising_filter = np.array([-1, 1])
falling_filter = np.array([1, -1])

# 3. Compute the full convolutions
conv_rising = np.convolve(signal, rising_filter, mode='full')
conv_falling = np.convolve(signal, falling_filter, mode='full')

# 3a. Stack first-level convolutions and define a complex filter
combined_conv = np.vstack([conv_rising, conv_falling])

# This filter detects a sequence of rise, fall, fall, rise events
# separated by 10 time steps, matching the signal we created.
complex_filter = np.zeros((2, 31))
complex_filter[0, 0] = 1; complex_filter[1, 0] = 0   # Rise
complex_filter[0, 10] = 0; complex_filter[1, 10] = 1  # Fall
complex_filter[0, 20] = 0; complex_filter[1, 20] = 1  # Fall
complex_filter[0, 30] = 1; complex_filter[1, 30] = 0   # Rise

# 3b. Compute the second-level convolution to detect the complex pattern
complex_conv_output = correlate2d(combined_conv, complex_filter, mode='valid')[0]


# 4. Set up the plot
fig, axs = plt.subplots(3, 2, figsize=(12, 12), gridspec_kw={'height_ratios': [1, 1, 1]})
fig.suptitle('Hierarchical Convolution Visualization', fontsize=16)

# --- Rising Filter Subplots ---
ax1, ax2 = axs[0, 0], axs[0, 1]
ax1.set_title('Filter Sliding Over Signal (Rising)')
ax1.plot(signal, label='Original Signal', color='b')
signal_line, = ax1.plot([], [], 'r-', lw=2, label='Filter')
filter_overlay, = ax1.plot([], [], 'ro', markersize=8)
ax1.set_xlim(0, len(signal))
ax1.set_ylim(-0.2, 1.2)
ax1.legend(loc='upper left')
ax1.grid(True)

ax2.set_title('Resulting Convolution (Rising)')
conv_line_rising, = ax2.plot([], [], 'g-', lw=2, label='Convolution Result')
ax2.set_xlim(0, len(conv_rising))
ax2.set_ylim(np.min(conv_rising) - 0.2, np.max(conv_rising) + 0.2)
ax2.legend(loc='upper left')
ax2.grid(True)

# --- Falling Filter Subplots ---
ax3, ax4 = axs[1, 0], axs[1, 1]
ax3.set_title('Filter Sliding Over Signal (Falling)')
ax3.plot(signal, label='Original Signal', color='b')
signal_line_falling, = ax3.plot([], [], 'm-', lw=2, label='Filter')
filter_overlay_falling, = ax3.plot([], [], 'mo', markersize=8)
ax3.set_xlim(0, len(signal))
ax3.set_ylim(-0.2, 1.2)
ax3.legend(loc='upper left')
ax3.grid(True)

ax4.set_title('Resulting Convolution (Falling)')
conv_line_falling, = ax4.plot([], [], 'orange', lw=2, label='Convolution Result')
ax4.set_xlim(0, len(conv_falling))
ax4.set_ylim(np.min(conv_falling) - 0.2, np.max(conv_falling) + 0.2)
ax4.legend(loc='upper left')
ax4.grid(True)

# --- New subplots for combined view and complex convolution ---
ax5 = axs[2, 0]
ax5.set_title('First-Level Convolution Outputs')
ax5.plot(conv_rising, label='Rising Conv', color='g')
ax5.plot(conv_falling, label='Falling Conv', color='orange')
ax5.set_xlim(0, len(conv_rising))
ax5.legend(loc='upper left')
ax5.grid(True)

ax6 = axs[2, 1]
ax6.set_title('Complex Pattern Detection (rise-fall-fall-rise)')
# The output of 'valid' correlation is plotted against its frame index.
# A peak indicates the start of the detected pattern.
ax6.plot(np.arange(len(complex_conv_output)), complex_conv_output, 'r-', lw=2, label='Complex Conv Output')
ax6.set_xlim(0, len(conv_rising))
ax6.legend(loc='upper left')
ax6.grid(True)

plt.tight_layout(rect=[0, 0, 1, 0.96])

# 5. Animation function
def animate(i):
    # Frame `i` corresponds to the position of the filter's center
    
    # --- Rising Filter ---
    # Update the sliding filter's position on the signal plot
    start_idx = max(0, i - len(rising_filter) // 2)
    end_idx = min(len(signal), i + len(rising_filter) // 2 + 1)
    
    # The part of the signal the filter is currently over
    signal_segment = signal[start_idx:end_idx]
    
    # We visualize the filter itself "at" the signal's height for clarity
    filter_viz = signal_segment
    
    signal_line.set_data(np.arange(start_idx, end_idx), filter_viz)
    filter_overlay.set_data(np.arange(start_idx, end_idx), filter_viz)
    
    # Update the convolution result plot
    conv_line_rising.set_data(np.arange(i + 1), conv_rising[:i + 1])

    # --- Falling Filter ---
    # Update the sliding filter's position on the signal plot
    start_idx_f = max(0, i - len(falling_filter) // 2)
    end_idx_f = min(len(signal), i + len(falling_filter) // 2 + 1)
    
    signal_segment_f = signal[start_idx_f:end_idx_f]
    filter_viz_f = signal_segment_f
    
    signal_line_falling.set_data(np.arange(start_idx_f, end_idx_f), filter_viz_f)
    filter_overlay_falling.set_data(np.arange(start_idx_f, end_idx_f), filter_viz_f)
    
    # Update the convolution result plot
    conv_line_falling.set_data(np.arange(i + 1), conv_falling[:i + 1])
    
    return (signal_line, filter_overlay, conv_line_rising,
            signal_line_falling, filter_overlay_falling, conv_line_falling)

# 6. Create and save the animation
# The number of frames should be the length of the full convolution
num_frames = len(conv_rising)
ani = animation.FuncAnimation(fig, animate, frames=num_frames,
                              interval=50, blit=True, repeat=False)

# Save the animation as a GIF
writer = animation.PillowWriter(fps=20)
ani.save('convolution_animation.gif', writer=writer)

plt.show()

print("Animation saved as convolution_animation.gif")