"""Strict counts for finite research algorithms; floats cannot disable limits."""


def require_count(value, name, *, minimum=1, maximum=None):
    if (type(value) is not int or value < minimum or
            (maximum is not None and value > maximum)):
        interval = f'>= {minimum}' if maximum is None else f'in [{minimum}, {maximum}]'
        raise ValueError(f'{name} must be an integer {interval}')
    return value
