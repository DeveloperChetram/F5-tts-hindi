import os
import subprocess
import platform
from setuptools import setup, find_packages
from setuptools.command.install import install


def install_ffmpeg():
    system = platform.system()

    try:
        # Check if ffmpeg already exists
        subprocess.run(["ffmpeg", "-version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        print("FFmpeg already installed.")
        return
    except FileNotFoundError:
        print("FFmpeg not found. Installing...")

    if system == "Linux":
        subprocess.check_call(["sudo", "apt", "update"])
        subprocess.check_call(["sudo", "apt", "install", "-y", "ffmpeg"])

    elif system == "Darwin":
        subprocess.check_call(["brew", "install", "ffmpeg"])

    elif system == "Windows":
        print("Please install FFmpeg manually from https://ffmpeg.org/download.html")

    else:
        print("Unsupported OS. Install FFmpeg manually.")


class CustomInstall(install):
    def run(self):
        install_ffmpeg()
        install.run(self)


with open("requirements.txt") as f:
    requirements = f.read().splitlines()


setup(
    name="f5_hindi_tts",
    version="0.1.0",
    author="Chetram Patel",
    description="Hindi F5-TTS Controlled Inference System",
    packages=find_packages(),
    install_requires=requirements,
    python_requires=">=3.8",
    cmdclass={
        "install": CustomInstall,
    },
)
