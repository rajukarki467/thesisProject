import numpy as np


def select_ecg_channel(record):

    channel_names = [
        name.strip().upper()
        for name in record.sig_name
    ]

    if "MLII" in channel_names:
        index = channel_names.index("MLII")

    else:
        index = 0

    signal = record.p_signal[:, index]

    return signal, record.sig_name[index]