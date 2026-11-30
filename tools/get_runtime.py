"""Install the verified CPU ONNX Runtime SDK in vendor/ort for this project."""
import hashlib
import platform
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

URL = "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/1.22.0/microsoft.ml.onnxruntime.1.22.0.nupkg"
DIGEST = "d571e63a2329baacb713f441e65ad75284de354db6e1ac435fe4bebbb417986a"


def main():
    system = platform.system()
    if system not in {"Windows", "Linux"} or platform.machine().lower() not in {"amd64", "x86_64"}:
        raise SystemExit("The bundled SDK installer supports Windows x64 and Linux x64.")
    destination = Path(__file__).resolve().parents[1] / "vendor" / "ort"
    prefix = "runtimes/" + ("win-x64" if system == "Windows" else "linux-x64") + "/native/"
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "sdk.zip"
        urllib.request.urlretrieve(URL, archive)
        with archive.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != DIGEST:
                raise SystemExit("SDK checksum mismatch")
        with zipfile.ZipFile(archive) as z:
            for member in z.namelist():
                if member.startswith("build/native/include/") and member.endswith(".h"):
                    folder = "include"
                elif member.startswith(prefix) and member.endswith((".dll", ".lib", ".so")):
                    folder = "lib"
                else:
                    continue
                target = destination / folder / Path(member).name
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(member) as src, target.open("wb") as out:
                    shutil.copyfileobj(src, out)
    if system == "Linux":
        # The NuGet Linux binary advertises this SONAME.
        soname = destination / "lib" / "libonnxruntime.so.1"
        if not soname.exists():
            soname.symlink_to("libonnxruntime.so")
    print(destination)


if __name__ == "__main__":
    main()
