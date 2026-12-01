"""Скачать только Unitree Go2 из официального MuJoCo Menagerie."""

from pathlib import Path
import urllib.request
import xml.etree.ElementTree as ET


# Фиксированная версия модели: повторный запуск не изменит физику робота.
REVISION = "f3b6013629c7b94f8ee93fd977b161fa8350f9bc"
BASE_URL = (
    "https://raw.githubusercontent.com/google-deepmind/"
    f"mujoco_menagerie/{REVISION}/unitree_go2"
)
MODEL_DIR = Path(__file__).resolve().parent / "models" / "unitree_go2"


def download(relative_path):
    destination = MODEL_DIR / relative_path
    if destination.is_file():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Скачивание {relative_path}", flush=True)
    request = urllib.request.Request(
        f"{BASE_URL}/{relative_path}", headers={"User-Agent": "go2-mujoco-demo"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        content = response.read()
    # Незавершённая загрузка не оставляет файл с именем готового ресурса.
    temporary = destination.with_suffix(destination.suffix + ".part")
    temporary.write_bytes(content)
    temporary.replace(destination)


def main():
    for filename in ("go2.xml", "LICENSE", "README.md"):
        download(filename)
    root = ET.parse(MODEL_DIR / "go2.xml").getroot()
    for mesh in root.findall("./asset/mesh"):
        download("assets/" + mesh.attrib["file"])
    print(f"Модель готова: {MODEL_DIR}")


if __name__ == "__main__":
    main()
