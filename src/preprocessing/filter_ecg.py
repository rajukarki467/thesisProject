from scipy.signal import butter, sosfiltfilt


def butterworth_filter(
    signal,
    fs=360,
    lowcut=0.5,
    highcut=40.0,
    order=3
):

    nyquist = fs / 2

    low = lowcut / nyquist
    high = highcut / nyquist

    sos = butter(
        order,
        [low, high],
        btype="bandpass",
        output="sos"
    )

    filtered = sosfiltfilt(sos, signal)

    return filtered