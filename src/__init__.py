"""源码包根目录，同时在导入任何子模块前屏蔽 transformers 的 __path__ 警告刷屏。"""

import logging
import os
import warnings

# 必须在 transformers 被导入前设置，它只在初始化时读一次；
# 且只能静默 logger.warning_advice()，对 logger.warning() 无效。
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

# Python 3.13+ 在命名空间包的子模块导入中访问 __path__ 会反复报 DeprecationWarning
warnings.filterwarnings(
    "ignore",
    message=r".*Accessing `__path__`.*",
    category=DeprecationWarning,
)


# transformers 5.x 走 logger.warning() 输出同类消息，环境变量与 warnings 都拦不住，
# 只能在 logging 层加过滤器。
class _TransformersPathFilter(logging.Filter):
    """丢弃 '[transformers] Accessing `__path__` from ...' 类日志。"""

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        return "Accessing `__path__`" not in msg


logging.getLogger("transformers").addFilter(_TransformersPathFilter())

__all__ = ["mcp_server", "core", "ingestion", "libs", "observability"]
