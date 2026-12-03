import numpy as np


AAMI_MAPPING = {
    "N": ["N", "L", "R", "e", "j"],
    "S": ["A", "a", "J", "S"],
    "V": ["V", "E"],
    "F": ["F"],
    "Q": ["/", "f", "Q"]
}


SYMBOL_TO_AAMI = {
    symbol: label
    for label, symbols in AAMI_MAPPING.items()
    for symbol in symbols
}


def map_aami_labels(symbols):

    return np.array([
        SYMBOL_TO_AAMI[symbol]
        for symbol in symbols
        if symbol in SYMBOL_TO_AAMI
    ])