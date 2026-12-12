
CHARACTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,:-/()!"

char_to_idx = {
    char: index + 1
    for index, char in enumerate(CHARACTERS)
}

idx_to_char = {
    index: char
    for char, index in char_to_idx.items()
}


def decode_text(indices):

    return "".join(
        idx_to_char[index]
        for index in indices
        if index in idx_to_char
    )


def ctc_greedy_decode(log_probs, input_lengths=None):

    predictions = log_probs.argmax(dim=2).permute(1, 0)

    results = []

    for batch_index, sequence in enumerate(predictions):

        if input_lengths is not None:
            sequence = sequence[:input_lengths[batch_index]]

        decoded = []
        previous = None

        for token in sequence.tolist():

            if token != previous and token != 0:
                decoded.append(token)

            previous = token

        results.append(decode_text(decoded))

    return results
