"""Backward-compatible launcher for the packaged research dashboard."""

from fyp_biometric.dashboard import (
    INDEX_HTML,
    SecurityMiddleware,
    Settings,
    app,
    create_app,
    is_loopback_host,
    main,
)

__all__ = [
    'INDEX_HTML', 'SecurityMiddleware', 'Settings', 'app', 'create_app',
    'is_loopback_host', 'main',
]


if __name__ == '__main__':
    main()
