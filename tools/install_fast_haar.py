"""Install the compatible official WTConv Haar kernels in the current environment.

The upstream repository does not have Python packaging metadata. This script
packages its unchanged fast_wtconv directory from a fixed upstream revision.
CUDA compilation happens at first use and requires nvcc and a C++ compiler.
"""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


REPOSITORY = "https://github.com/BGU-CS-VIL/WTConv.git"
# The official README identifies this revision as the last compatible old API.
REVISION = "1e9a25ca769f5a45c8d2dd2cad2040bb6367d7eb"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", action="store_true", help="Install into the current user's Python site-packages")
    parser.add_argument("--wheel-dir", type=Path, help="Build a wheel here instead of installing (for an offline CUDA host)")
    args = parser.parse_args()
    if args.user and args.wheel_dir:
        parser.error("--user cannot be combined with --wheel-dir")
    if shutil.which("git") is None:
        parser.error("git is required to fetch the pinned upstream source")
    with tempfile.TemporaryDirectory(prefix="mobilemambav2-fast-haar-") as temp:
        source = Path(temp) / "source"
        subprocess.run(["git", "init", "--quiet", str(source)], check=True)
        subprocess.run(["git", "-C", str(source), "fetch", "--quiet", "--depth=1", REPOSITORY, REVISION], check=True, timeout=180)
        subprocess.run(["git", "-C", str(source), "checkout", "--quiet", "--detach", "FETCH_HEAD"], check=True)
        package = Path(temp) / "package"
        package.mkdir()
        shutil.copytree(source / "fast_wtconv", package / "fast_wtconv")
        shutil.copy2(source / "LICENSE", package / "LICENSE")
        (package / "setup.py").write_text(
            "from setuptools import setup, find_namespace_packages\n"
            "setup(name='mobilemambav2-fast-haar', version='0.0.0+1e9a25c',\n"
            "      description='Official WTConv Haar CUDA kernels pinned for MobileMambaV2',\n"
            "      url='https://github.com/BGU-CS-VIL/WTConv',\n"
            "      license_files=['LICENSE'],\n"
            "      packages=find_namespace_packages(include=['fast_wtconv', 'fast_wtconv.*']),\n"
            "      package_data={'': ['*.cu', '*.cpp', '*.h', '*.cuh', '*.metal']},\n"
            "      python_requires='>=3.10')\n"
        )
        command = [sys.executable, "-m", "pip", "--disable-pip-version-check"]
        if args.wheel_dir:
            command.extend(["wheel", "--wheel-dir", str(args.wheel_dir.resolve())])
        else:
            command.append("install")
        command.extend(["--no-deps", "--no-build-isolation"])
        if args.user:
            command.append("--user")
        subprocess.run(command + [str(package)], check=True)
    if args.wheel_dir:
        print(f"Fast Haar wheel saved to {args.wheel_dir}. Install it with pip on the CUDA host.")
    else:
        print("Installed compatible Fast Haar kernels. The first CUDA call builds the extension with nvcc.")


if __name__ == "__main__":
    main()
