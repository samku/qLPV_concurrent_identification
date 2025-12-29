import numpy as np

def get_multisine(N, nu, u_lim, dt=0.01, f_min=0.01, f_max_percent=0.8, type='odd'):
    """
    Generates a Random Phase Multisine signal for system identification.
    
    Args:
        N (int): Number of time steps.
        nu (int): Number of input channels.
        u_lim (np.array): Limit for each input [lim_u1, lim_u2, ...].
        dt (float): Sampling time step.
        f_min (float): Minimum excitation frequency (Hz).
        f_max_percent (float): Percentage of Nyquist frequency to excite (0.0 to 1.0).
        type (str): 'full' for all bins, 'odd' for odd bins only (good for nonlinearity detection).
    
    Returns:
        U (np.array): Input signal of shape (N, nu).
    """
    fs = 1.0 / dt
    f_nyq = fs / 2.0
    f_max = f_max_percent * f_nyq
    
    # Frequency resolution
    df = fs / N
    
    # Identify frequency bins to excite
    k_min = int(np.ceil(f_min / df))
    k_max = int(np.floor(f_max / df))
    
    # Initialize output array
    U_multisine = np.zeros((N, nu))
    
    for i in range(nu):
        # Create spectrum container
        spectrum = np.zeros(N, dtype=complex)
        
        # Select bins based on type
        excited_bins = []
        for k in range(k_min, k_max + 1):
            if type == 'odd':
                if k % 2 != 0: # Only odd harmonics
                    excited_bins.append(k)
            else:
                excited_bins.append(k) # All bins
                
        # Generate random phases (Uniform [0, 2pi])
        # This minimizes the crest factor (avoids huge amplitude spikes)
        phases = np.random.uniform(0, 2 * np.pi, len(excited_bins))
        
        # Fill spectrum
        for idx, k in enumerate(excited_bins):
            spectrum[k] = np.exp(1j * phases[idx])
            spectrum[N - k] = np.conj(spectrum[k]) # Conjugate symmetry for real signal
            
        # Inverse FFT to get time domain
        u_time = np.fft.ifft(spectrum).real
        
        # Normalize to [-1, 1] range
        # We maximize volume while avoiding clipping
        max_val = np.max(np.abs(u_time))
        if max_val > 0:
            u_time = u_time / max_val
            
        # Scale to system limits
        # u_lim[i] is the limit for the i-th input channel
        U_multisine[:, i] = u_time * u_lim[i]
        
    return U_multisine