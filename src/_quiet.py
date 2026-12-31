"""Suppress upstream deprecation warnings that fire at import time.

Each filter targets one specific upstream warning, audited and confirmed not
actionable from this repo. Filters match by message regex so a new warning
under the same category still surfaces.

Import this module FIRST in any entry point that loads the graph (FastAPI,
eval runners) so the filters install before the noisy upstream imports run.
"""
import warnings


def _install_filters() -> None:
    # langgraph 0.6.11 的 cache 模块会导入 JsonPlusSerializer；其 Reviver
    # 构造函数会针对 allowed_objects 发出 pending-deprecation 警告。此问题只在
    # langgraph 1.x（主版本升级）中修复。
    warnings.filterwarnings(
        "ignore",
        message=r".*allowed_objects.*will change in a future version.*",
    )

    # uvicorn[standard] 的 websockets adapter 会导入 websockets.legacy。
    warnings.filterwarnings(
        "ignore",
        message=r"websockets\.(server\.WebSocketServerProtocol|legacy)",
        category=DeprecationWarning,
    )

    # protobuf C 扩展类型——为 Python 3.14 做准备；修复位于 protobuf 上游项目。
    warnings.filterwarnings(
        "ignore",
        message=r"Type google\.protobuf\.pyext\._message\.",
        category=DeprecationWarning,
    )


_install_filters()

# langchain_core/__init__.py 和 langchain/__init__.py 都会在导入时调用
# surface_langchain_deprecation_warnings()，并在过滤器列表第 0 位插入
# ("default", None, LangChain[Pending]DeprecationWarning)，排在此前安装的过滤器之前。
# 先强制导入这两个包，确保其过滤器已设置，然后再将我们的过滤器重新安装到最前面。
for _pkg in ("langchain_core", "langchain"):
    try:
        __import__(_pkg)
    except ImportError:
        pass
_install_filters()
