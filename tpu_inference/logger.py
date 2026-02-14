# SPDX-License-Identifier: Apache-2.0

try:
    from vllm.logger import _VllmLogger
    from vllm.logger import init_logger as init_vllm_logger
except ImportError:
    # Fallback if vllm not available
    class _VllmLogger:
        def info(self, msg): pass
        def warning(self, msg): pass
        def error(self, msg): pass
        def debug(self, msg): pass

    def init_vllm_logger(name):
        return _VllmLogger()


def init_logger(name: str) -> _VllmLogger:
    # Prepend the root "vllm" to the module path to use vllm's configured logger.
    patched_name = "vllm." + name
    return init_vllm_logger(patched_name)
