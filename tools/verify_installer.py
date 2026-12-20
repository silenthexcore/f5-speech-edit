# -*- coding: utf-8 -*-
"""静默安装 + 自检 + 静默卸载 的完整回归脚本（验证安装包本身可用）。

用法：python verify_installer.py [安装包路径]
"""
import glob
import os
import subprocess
import sys
import time


def main():
    pattern = sys.argv[1] if len(sys.argv) > 1 else r"dist\installer\F5SpeechEdit-Setup-*.exe"
    matches = glob.glob(pattern)
    if not matches:
        print("[FAIL] 找不到安装包:", pattern)
        return 1
    # 目录里可能留有旧版安装包，默认取最新生成的那个
    matches.sort(key=os.path.getmtime, reverse=True)
    installer = os.path.abspath(matches[0])
    print("installer:", installer, f"{os.path.getsize(installer) / 1024 / 1024:.1f} MB")

    target = os.path.join(os.environ.get("TEMP", "."), "f5_install_test")
    if os.path.isdir(target):
        subprocess.run(["cmd", "/c", "rmdir", "/s", "/q", target], capture_output=True)

    print("1) 静默安装到", target)
    r = subprocess.run([installer, "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART",
                        f"/DIR={target}", "/LOG=" + os.path.join(target + "_install.log")],
                       timeout=1800)
    if r.returncode != 0:
        print("[FAIL] 安装返回码", r.returncode)
        return 1

    exe = os.path.join(target, "F5SpeechEdit.exe")
    if not os.path.isfile(exe):
        print("[FAIL] 安装后没有 F5SpeechEdit.exe")
        return 1
    print("2) 主程序存在:", exe)

    # 瘦客户端：安装目录应带流水线源码与运行环境依赖清单
    for rel in (os.path.join("app", "pipeline.py"),
                os.path.join("app", "f5_shim.py"),
                "requirements-runtime.txt",
                "README.txt"):
        if not os.path.isfile(os.path.join(target, rel)):
            print("[FAIL] 安装后缺少文件:", rel)
            return 1
    print("   流水线源码与依赖清单齐全")

    print("3) 运行 --selftest")
    p = subprocess.run([exe, "--selftest"], timeout=900)
    print("   exit:", p.returncode)
    if p.returncode != 0:
        report = os.path.join(os.environ.get("LOCALAPPDATA", ""), "F5SpeechEdit", "logs", "selftest.txt")
        if os.path.isfile(report):
            print(open(report, encoding="utf-8").read())
        print("[FAIL] 自检未通过")
        return 1

    print("4) 静默卸载")
    uninst = os.path.join(target, "unins000.exe")
    if not os.path.isfile(uninst):
        print("[FAIL] 缺少卸载程序")
        return 1
    p = subprocess.run([uninst, "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART"],
                       timeout=900)
    time.sleep(3)
    left = os.path.isdir(target) and os.listdir(target)
    print("5) 卸载后残留:", left)

    ok = p.returncode == 0 and not left
    print("结果：", "通过" if ok else f"失败（卸载返回码 {p.returncode}，残留 {left}）")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
