"""
教材学习助手 - 启动脚本

通过浏览器访问 http://localhost:8000
"""

import argparse
import os
import sys
import webbrowser
from pathlib import Path

# 确保 src/ 目录在 sys.path 中
_src_dir = Path(__file__).parent.resolve()
if str(_src_dir) not in sys.path:
    sys.path.insert(0, str(_src_dir))

import uvicorn
import config


def main():
    parser = argparse.ArgumentParser(description="教材学习助手")
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Web 服务端口（默认 8000）",
    )
    args = parser.parse_args()

    port = args.port
    host = os.getenv("HOST", "0.0.0.0")

    print()
    print("=" * 50)
    print("  教材学习助手")
    print("=" * 50)
    print(f"  访问地址: http://localhost:{port}")
    print(f"  API 文档: http://localhost:{port}/docs")
    print("=" * 50)
    print()

    def open_browser():
        webbrowser.open(f"http://localhost:{port}")

    import threading
    threading.Timer(1.5, open_browser).start()

    uvicorn.run(
        "api:app",
        host=host,
        port=port,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()
