"""Normalize OpenVINO device reporting across plugins."""


def verify_device(reported, expected):
    devices = [reported] if isinstance(reported, str) else reported
    if not devices or any(d.split(".")[0] != expected for d in devices):
        raise RuntimeError(f"Expected {expected}, got {reported}")
