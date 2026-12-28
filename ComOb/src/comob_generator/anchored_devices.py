"""Explicit CUDA device routing for bounded CPU-first recovery."""


def parse_devices(value):
    if value is None:
        return ()
    try:
        devices=tuple(int(item.strip()) for item in value.split(','))
    except (AttributeError,ValueError) as exc:
        raise ValueError('GPU devices must be comma-separated nonnegative integers') from exc
    if not devices or any(device<0 for device in devices) or len(set(devices))!=len(devices):
        raise ValueError('GPU devices must be distinct nonnegative integers')
    return devices
