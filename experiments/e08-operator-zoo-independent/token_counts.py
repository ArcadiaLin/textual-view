from collections.abc import Mapping


def sequence_length(encoded):
    """Handle tokenizer APIs returning either token IDs or a BatchEncoding."""
    if isinstance(encoded,Mapping):encoded=encoded['input_ids']
    if len(encoded) and isinstance(encoded[0],(list,tuple)):
        if len(encoded)!=1:raise ValueError('expected exactly one sequence')
        encoded=encoded[0]
    return len(encoded)
